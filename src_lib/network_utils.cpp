#include "../include/pirate/network_utils.hpp"
#include "../include/pirate/utils.hpp"    // AtomicPrint

#include <cstdlib>   // getenv()
#include <cstring>
#include <mutex>     // call_once()
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include <arpa/inet.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <sstream>
#include <iostream>
#include <stdexcept>

#include <ksgpu/xassert.hpp>  // note: defines _unlikely()
#include <ksgpu/rand_utils.hpp>  // ksgpu::default_rng()

#include <absl/log/globals.h>    // absl::SetMinLogLevel()

using namespace std;


namespace pirate {
#if 0
}   // pacify editor auto-indent
#endif


// -------------------------------------------------------------------------------------------------


inline string errstr(const string &func_name)
{
    stringstream ss;
    ss << func_name << "() failed: " << strerror(errno);
    return ss.str();
}

inline string errstr(int fd, const string &func_name)
{
    if (fd < 0) {
        stringstream ss;
        ss << func_name << "() called on uninitialized object";
        return ss.str();
    }

    return errstr(func_name);
}

static void inet_pton_x(struct sockaddr_in &saddr, const string &ip_addr, uint16_t port)
{
    memset(&saddr, 0, sizeof(saddr));

    saddr.sin_family = AF_INET;
    saddr.sin_port = htons(port);   // note htons() here!
    
    int err = inet_pton(AF_INET, ip_addr.c_str(), &saddr.sin_addr);
    
    if (err < 0) {
        stringstream ss;
        ss << "inet_pton() failed: " << strerror(errno);
        throw runtime_error(ss.str());
    }

    if (err == 0) {
        stringstream ss;
        ss << "invalid IPv4 address: '" << ip_addr << "'";
        throw runtime_error(ss.str());
    }
}


// -------------------------------------------------------------------------------------------------


Socket::Socket(int domain, int type, int protocol)
{
    this->fd = socket(domain, type, protocol);

    if (_unlikely(fd < 0))
        throw runtime_error(errstr("socket"));
}


void Socket::connect(const std::string &ip_addr, uint16_t port)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::connect() called on uninitialized socket");

    struct sockaddr_in saddr;
    inet_pton_x(saddr, ip_addr, port);

    int err = ::connect(this->fd, (const struct sockaddr *) &saddr, sizeof(saddr));

    if (_unlikely(err < 0))
        throw runtime_error(errstr(fd, "Socket::connect"));
}


void Socket::start_connect(const std::string &ip_addr, uint16_t port)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::start_connect() called on uninitialized socket");

    struct sockaddr_in saddr;
    inet_pton_x(saddr, ip_addr, port);

    // Temporarily put the socket in non-blocking mode, so that ::connect()
    // returns immediately (with the TCP handshake continuing in the kernel).
    // wait_for_connect() restores blocking mode when the connection completes,
    // unless set_nonblocking() was previously called.
    int flags = fcntl(this->fd, F_GETFL);

    if (_unlikely(flags < 0))
        throw runtime_error(errstr(fd, "Socket::start_connect: F_GETFL fcntl"));
    if (_unlikely(fcntl(this->fd, F_SETFL, flags | O_NONBLOCK) < 0))
        throw runtime_error(errstr(fd, "Socket::start_connect: F_SETFL fcntl"));

    int err = ::connect(this->fd, (const struct sockaddr *) &saddr, sizeof(saddr));

    // EINPROGRESS is the expected "handshake underway" case.
    if (_unlikely((err < 0) && (errno != EINPROGRESS)))
        throw runtime_error(errstr(fd, "Socket::start_connect"));
}


bool Socket::wait_for_connect(int timeout_ms)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::wait_for_connect() called on uninitialized socket");

    struct pollfd pfd;
    pfd.fd = this->fd;
    pfd.events = POLLOUT;
    pfd.revents = 0;

    int ret = poll(&pfd, 1, timeout_ms);

    if (_unlikely(ret < 0))
        throw runtime_error(errstr(fd, "Socket::wait_for_connect: poll"));

    // Timeout expired; handshake still in progress. The caller may recheck
    // its stop flag and call wait_for_connect() again.
    if (ret == 0)
        return false;

    // Socket is writable (or in an error state); retrieve the connect() result.
    int so_error = 0;
    socklen_t len = sizeof(so_error);
    this->getopt(SOL_SOCKET, SO_ERROR, &so_error, &len);

    if (_unlikely(so_error != 0)) {
        errno = so_error;
        throw runtime_error(errstr(fd, "Socket::wait_for_connect"));
    }

    // Connected. Restore blocking mode, unless set_nonblocking() was called earlier.
    if (!this->nonblocking) {
        int flags = fcntl(this->fd, F_GETFL);

        if (_unlikely(flags < 0))
            throw runtime_error(errstr(fd, "Socket::wait_for_connect: F_GETFL fcntl"));
        if (_unlikely(fcntl(this->fd, F_SETFL, flags & ~O_NONBLOCK) < 0))
            throw runtime_error(errstr(fd, "Socket::wait_for_connect: F_SETFL fcntl"));
    }

    return true;
}


void Socket::bind(const std::string &ip_addr, uint16_t port)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::bind() called on uninitialized socket");

    struct sockaddr_in saddr;
    inet_pton_x(saddr, ip_addr, port);

    int err = ::bind(this->fd, (const struct sockaddr *) &saddr, sizeof(saddr));
    
    if (_unlikely(err < 0))
        throw runtime_error(errstr(fd, "Socket::bind"));
}


void Socket::listen(int backlog)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::listen() called on uninitialized socket");

    int err = ::listen(fd, backlog);

    if (_unlikely(err < 0))
        throw runtime_error(errstr(fd, "Socket::listen"));
}


void Socket::close() noexcept
{
    if (fd < 0)
        return;

    int err = ::close(fd);

    this->fd = -1;
    this->zerocopy = false;
    this->connreset = false;
    this->nonblocking = false;
    this->eof = false;

    // Reset test-instrumentation state too, for symmetry with the
    // other bool resets.
    this->reads_are_misbehaving = false;

    if (_unlikely(err < 0)) {
        // Best-effort logging: errstr() allocates a stringstream and string,
        // so it can throw bad_alloc. Swallow that so close() stays noexcept
        // and is safe to call from the destructor / move-assignment. The try
        // now guards only errstr() and AtomicPrint's own buffering -- the
        // emission itself cannot throw, since ~AtomicPrint() hands off to
        // atomic_print(), which is noexcept and swallows write errors.
        try {
            AtomicPrint() << errstr("Socket::close");
        } catch (...) {
            // Nothing useful to do; close() is already past the
            // syscall and the bool state is reset.
        }
    }
}

    
long Socket::read(void *buf, long count)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::read() called on uninitialized socket");

    xassert(count > 0);

    if (reads_are_misbehaving)
        count = _misbehave_maxbytes(count);

    long nbytes = ::read(this->fd, buf, count);

    if (nbytes < 0) {
        if (nonblocking && ((errno == EAGAIN) || (errno == EWOULDBLOCK))) {
            errno = 0;
            return 0;  // would block, eof stays false
        }
        throw runtime_error(errstr(fd, "Socket::read"));
    }

    if (nbytes == 0)
        this->eof = true;  // connection closed (EOF)

    xassert(nbytes <= count);
    return nbytes;
}


long Socket::read_with_timeout(void *buf, long count, int timeout_ms)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::read_with_timeout() called on uninitialized socket");

    xassert(count > 0);

    // Negative timeout means blocking (same as read()).
    // Defer misbehavior to read() in that case, to avoid applying
    // it twice (compound truncation).
    if (timeout_ms < 0)
        return this->read(buf, count);

    if (reads_are_misbehaving)
        count = _misbehave_maxbytes(count);

    // For timeout_ms > 0, poll first. For timeout_ms == 0, skip the
    // poll and just attempt a single non-blocking recv -- one syscall.
    if (timeout_ms > 0) {
        struct pollfd pfd;
        pfd.fd = this->fd;
        pfd.events = POLLIN;
        pfd.revents = 0;

        int ret = poll(&pfd, 1, timeout_ms);

        if (_unlikely(ret < 0))
            throw runtime_error(errstr(fd, "Socket::read_with_timeout: poll"));

        if (ret == 0)
            return 0;   // timeout, eof stays false
    }

    // Single non-blocking recv. MSG_DONTWAIT lets us read without
    // changing the socket's blocking mode -- a fresh non-blocking
    // attempt either way (no poll wait so we don't sit, post-poll
    // we still want non-blocking semantics in case the data
    // disappeared between poll and recv -- unlikely but possible).
    long nbytes = ::recv(this->fd, buf, count, MSG_DONTWAIT);

    if (nbytes < 0) {
        // No data ready right now. After a successful poll this is
        // unexpected (data was advertised and then vanished), but
        // it can happen with e.g. SO_RCVLOWAT or signal-handling
        // edge cases. Treat as "no data, try again later".
        if ((errno == EAGAIN) || (errno == EWOULDBLOCK)) {
            errno = 0;
            return 0;
        }
        throw runtime_error(errstr(fd, "Socket::read_with_timeout: recv"));
    }

    if (nbytes == 0)
        this->eof = true;  // peer closed connection (EOF)

    xassert(nbytes <= count);
    return nbytes;
}


long Socket::send(const void *buf, long count, int flags)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::send() called on uninitialized socket");

    xassert(count > 0);

    if (_unlikely(connreset))
        throw runtime_error("Socket::send() called after connection was reset");
    
    if (zerocopy)
        flags |= MSG_ZEROCOPY;
    
    long nbytes = ::send(this->fd, buf, count, flags);

    if (nbytes < 0) {

        if (nonblocking && ((errno == EAGAIN) || (errno == EWOULDBLOCK))) {
            errno = 0;
            return 0;
        }

        // If receiver closes connection, then Socket::send() returns zero and sets Socket::connreset = true.
        // If Socket::send() is called subsequently (with Socket::connreset == true), then an exception is thrown.
        // This provides a mechanism for the sender to detect a closed connection.

        if (!connreset && ((errno == ECONNRESET) || (errno == EPIPE))) {
            connreset = true;
            errno = 0;
            return 0;
        }

        throw runtime_error(errstr(fd, "Socket::send"));
    }
    
    // Can send() return zero? If so, then this next line needs removal or rethinking.
    if (_unlikely(nbytes == 0))
        throw runtime_error("send() returned zero?!");

    xassert(nbytes <= count);
    return nbytes;
}


Socket Socket::accept()
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::accept() called on uninitialized socket");

    // FIXME currently throwing away sender's IP address
    sockaddr_in saddr_throwaway;
    socklen_t saddr_len = sizeof(saddr_throwaway);

    Socket ret;
    ret.fd = ::accept(fd, (struct sockaddr *) &saddr_throwaway, &saddr_len);

    if (_unlikely(ret.fd < 0))
        throw runtime_error(errstr(fd, "Socket::accept"));

    return ret;
}


Socket Socket::accept(int timeout_ms)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::accept() called on uninitialized socket");

    // Negative timeout means blocking (same as accept()).
    if (timeout_ms < 0)
        return this->accept();

    // Use poll() to implement timeout.
    struct pollfd pfd;
    pfd.fd = this->fd;
    pfd.events = POLLIN;
    pfd.revents = 0;

    int ret = poll(&pfd, 1, timeout_ms);

    if (_unlikely(ret < 0))
        throw runtime_error(errstr(fd, "Socket::accept: poll"));

    // Timeout expired.
    if (ret == 0)
        return Socket();

    // Socket is ready for accept().
    return this->accept();
}


void Socket::getopt(int level, int optname, void *optval, socklen_t *optlen)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::getopt() called on uninitialized socket");

    xassert(optval != nullptr);
    xassert(optlen != nullptr);

    int err = getsockopt(fd, level, optname, optval, optlen);
    
    if (_unlikely((err < 0)))
        throw runtime_error(errstr(fd, "getsockopt"));
}


void Socket::setopt(int level, int optname, const void *optval, socklen_t optlen)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::setopt() called on uninitialized socket");

    xassert(optval != nullptr);
        
    int err = setsockopt(fd, level, optname, optval, optlen);

    if (_unlikely(err < 0))
        throw runtime_error(errstr(fd, "setsockopt"));
}


void Socket::set_reuseaddr()
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::set_reuseaddr() called on uninitialized socket");

    int on = 1;
    int err = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));

    if (_unlikely(err < 0))
        throw runtime_error(errstr(fd, "Socket::set_reuseaddr"));
}


void Socket::set_nonblocking()
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::set_nonblocking() called on uninitialized socket");

    int flags = fcntl(this->fd, F_GETFL);
    
    if (_unlikely(flags < 0))
        throw runtime_error(errstr(fd, "Socket::set_nonblocking: F_GETFL fcntl"));

    int err = fcntl(this->fd, F_SETFL, flags | O_NONBLOCK);

    if (_unlikely(err < 0))
        throw runtime_error(errstr(fd, "Socket::set_nonblocking: F_SETFL fcntl"));

    this->nonblocking = true;
}


void Socket::set_pacing_rate(double bytes_per_sec)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::set_pacing_rate() called on uninitialized socket");

    xassert(bytes_per_sec >= 1.0);

    if (_unlikely(bytes_per_sec > 4.0e9)) {
        stringstream ss;
        ss << "Socket::set_pacing_rate(" << bytes_per_sec << "):"
           << " 'bytes_per_sec' values larger than 4e9 (i.e. 36 Gpbs) are not currently supported!"
           << " This is because setsockopt(SOL_SOCKET, SO_MAX_PACING_RATE) takes a uint32 argument."
           << " Suggested workaround: split output across multiple sockets/threads.";
        throw runtime_error(ss.str());
    }

    uint32_t b = uint32_t(bytes_per_sec + 0.5);
    int err = setsockopt(fd, SOL_SOCKET, SO_MAX_PACING_RATE, &b, sizeof(b));

    if (_unlikely(err < 0))
        throw runtime_error(errstr(fd, "Socket::set_pacing_rate"));
}
 

void Socket::set_zerocopy()
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::set_zerocopy() called on uninitialized socket");

    int on = 1;
    int err = setsockopt(fd, SOL_SOCKET, SO_ZEROCOPY, &on, sizeof(on));

    if (_unlikely(err < 0))
        throw runtime_error(errstr(fd, "Socket::set_zerocopy"));

    // If the 'zerocopy' flag is set, then MSG_ZEROCOPY will be included in future calls to send().
    this->zerocopy = true;
}


long Socket::send_with_timeout(const void *buf, long count, int timeout_ms)
{
    if (_unlikely(fd < 0))
        throw runtime_error("Socket::send_with_timeout() called on uninitialized socket");

    xassert(count > 0);

    if (_unlikely(connreset))
        throw runtime_error("Socket::send_with_timeout() called after connection was reset");

    // Negative timeout means blocking (same as send()).
    if (timeout_ms < 0)
        return this->send(buf, count);

    // Use poll() to implement timeout.
    struct pollfd pfd;
    pfd.fd = this->fd;
    pfd.events = POLLOUT;
    pfd.revents = 0;

    int ret = poll(&pfd, 1, timeout_ms);

    if (_unlikely(ret < 0))
        throw runtime_error(errstr(fd, "Socket::send_with_timeout: poll"));

    // Timeout expired.
    if (ret == 0)
        return 0;

    // Socket is ready for send().
    // Use MSG_DONTWAIT to avoid blocking even if poll() returned ready.
    int flags = MSG_DONTWAIT;
    if (zerocopy)
        flags |= MSG_ZEROCOPY;

    long nbytes = ::send(this->fd, buf, count, flags);

    if (nbytes < 0) {
        // Would block (shouldn't happen after poll, but handle it).
        // Note: if zerocopy is set, then this isn't a totally crazy possibility.
        // Otherwise, it only happens in corner cases (e.g. signal handling paths).
        if ((errno == EAGAIN) || (errno == EWOULDBLOCK)) {
            errno = 0;
            return 0;
        }

        // Connection reset by peer.
        if ((errno == ECONNRESET) || (errno == EPIPE)) {
            connreset = true;
            errno = 0;
            return 0;
        }

        throw runtime_error(errstr(fd, "Socket::send_with_timeout"));
    }

    // Shouldn't happen, but handle it.
    if (_unlikely(nbytes == 0))
        throw runtime_error("send() returned zero?!");

    xassert(nbytes <= count);
    return nbytes;
}


// Move constructor.
Socket::Socket(Socket &&s) noexcept
    : fd(s.fd), zerocopy(s.zerocopy), connreset(s.connreset), nonblocking(s.nonblocking), eof(s.eof),
      reads_are_misbehaving(s.reads_are_misbehaving)
{
    s.fd = -1;
}


// Move assignment-operator.
Socket &Socket::operator=(Socket &&s) noexcept
{
    this->close();
    this->fd = s.fd;
    this->zerocopy = s.zerocopy;
    this->connreset = s.connreset;
    this->nonblocking = s.nonblocking;
    this->eof = s.eof;
    this->reads_are_misbehaving = s.reads_are_misbehaving;

    s.fd = -1;
    return *this;
}


void Socket::set_misbehaving_reads()
{
    reads_are_misbehaving = true;
}


long Socket::_misbehave_maxbytes(long maxbytes)
{
    std::mt19937 &rng = ksgpu::default_rng();

    // Coin flip: 50% leave maxbytes alone.
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    if (coin(rng) >= 0.5)
        return maxbytes;

    // Replacement is in [1, maxbytes); skip when [1, 1) is empty.
    if (maxbytes <= 1)
        return maxbytes;

    // Log-uniform in [1, maxbytes): u ~ Uniform[0, log(maxbytes)),
    // result = floor(exp(u)) which lies in [1, maxbytes-1].
    std::uniform_real_distribution<double> log_dist(
        0.0, std::log(static_cast<double>(maxbytes)));
    double u = log_dist(rng);
    long new_max = static_cast<long>(std::floor(std::exp(u)));
    // Defensive clamp: floating-point edge cases could otherwise
    // produce 0 or maxbytes exactly.
    return std::max(1L, std::min(maxbytes - 1L, new_max));
}


// -------------------------------------------------------------------------------------------------


Epoll::Epoll(bool init_flag, bool close_on_exec)
{
    if (init_flag)
        this->initialize(close_on_exec);
}


void Epoll::initialize(bool close_on_exec)
{
    if (_unlikely(epfd >= 0))
        throw runtime_error("Epoll::initialize() called on already-initialized Epoll instance");

    int flags = close_on_exec ? EPOLL_CLOEXEC : 0;
    this->epfd = epoll_create1(flags);

    if (_unlikely(epfd < 0))
        throw runtime_error(errstr("epoll_create"));
}


void Epoll::close()
{
    if (epfd < 0)
        return;

    int err = ::close(epfd);
    this->epfd = -1;

    if (_unlikely(err < 0))
        AtomicPrint() << errstr("Epoll::close");
}


void Epoll::add_fd(int fd, struct epoll_event &ev)
{
    if (_unlikely(epfd < 0))
        throw runtime_error("Epoll::add_fd() called on uninitialized Epoll instance");

    int err = epoll_ctl(epfd, EPOLL_CTL_ADD, fd, &ev);

    if (_unlikely(err < 0))
        throw runtime_error(errstr(epfd, "Epoll::add_fd"));

    struct epoll_event ev0;
    memset(&ev0, 0, sizeof(ev0));
    this->events.push_back(ev0);
}


void Epoll::delete_fd(int fd)
{
    if (_unlikely(epfd < 0))
        throw runtime_error("Epoll::delete_fd() called on uninitialized Epoll instance");

    if (_unlikely(events.size() == 0))
        throw runtime_error("Epoll::delete_fd() called, but no fds have been added");

    // Note: the 'ev' argument to epoll_ctl(EPOLL_CTL_DEL) is ignored by the kernel,
    // but Linux kernels before 2.6.9 required a non-NULL pointer.
    int err = epoll_ctl(epfd, EPOLL_CTL_DEL, fd, nullptr);

    if (_unlikely(err < 0))
        throw runtime_error(errstr(epfd, "Epoll::delete_fd"));

    this->events.pop_back();
}


int Epoll::wait(int timeout_ms)
{
    if (_unlikely(epfd < 0))
        throw runtime_error("Epoll::wait() called on uninitialized Epoll instance");

    if (_unlikely(events.size() == 0))
        throw runtime_error("Epoll::wait() was called before Epoll::add_fd()");

    int ret = epoll_wait(epfd, &events[0], events.size(), timeout_ms);

    // A signal (e.g. Ctrl-Z/fg, or a debugger stop) makes epoll_wait() fail with EINTR.
    // That isn't an error: report "no events", as if the timeout had expired.
    if (_unlikely((ret < 0) && (errno == EINTR)))
        return 0;

    if (_unlikely(ret < 0))
        throw runtime_error(errstr(epfd, "Epoll::wait"));

    return ret;
}


// -------------------------------------------------------------------------------------------------


void parse_ip_address(const string &address, string &ip_addr, uint16_t &port)
{
    size_t colon_pos = address.rfind(':');
    if (colon_pos == string::npos)
        throw runtime_error("parse_ip_address: invalid address '" + address + "' (expected 'ip:port' format)");

    ip_addr = address.substr(0, colon_pos);
    string port_str = address.substr(colon_pos + 1);

    if (ip_addr.empty())
        throw runtime_error("parse_ip_address: invalid address '" + address + "' (empty IP)");
    if (port_str.empty())
        throw runtime_error("parse_ip_address: invalid address '" + address + "' (empty port)");

    long port_long;
    try {
        port_long = stol(port_str);
    } catch (...) {
        throw runtime_error("parse_ip_address: invalid port in address '" + address + "'");
    }

    if ((port_long <= 0) || (port_long > 65535))
        throw runtime_error("parse_ip_address: invalid port in address '" + address + "'");

    port = static_cast<uint16_t>(port_long);
}


// Returns true for loopback hosts. Uses a cheap "127." prefix test for IPv4
// (127.0.0.0/8) rather than full octet parsing; a malformed host like
// "127.evil" is not a routable non-loopback address anyway. Accepts both "::1"
// and the bracketed "[::1]" form, since parse_ip_address() (splitting on the
// LAST ':') yields "::1" for "::1:7000" and "[::1]" for "[::1]:7000".
bool is_loopback_address(const string &host)
{
    if (host == "localhost") return true;
    if (host == "::1" || host == "[::1]") return true;
    if (host.rfind("127.", 0) == 0) return true;   // 127.0.0.0/8
    return false;
}


void silence_grpc_info()
{
    static std::once_flag flag;

    std::call_once(flag, []() {
        // gRPC applies GRPC_VERBOSITY when it is first used, which may be before this call, so
        // setting the level here could override it.
        if (getenv("GRPC_VERBOSITY"))
            return;

        AtomicPrint(2) << "Hiding gRPC INFO messages (to see them, set GRPC_VERBOSITY=INFO)";

        // gRPC logs through absl. The level can't be set with GRPC_VERBOSITY, since gRPC 1.81
        // doesn't accept GRPC_VERBOSITY=WARNING.
        absl::SetMinLogLevel(absl::LogSeverityAtLeast::kWarning);
    });
}


} // namespace pirate
