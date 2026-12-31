#ifndef _PIRATE_NETWORK_UTILS_HPP
#define _PIRATE_NETWORK_UTILS_HPP

#include <string>
#include <vector>
#include <sys/socket.h>  // socklen_t
#include <sys/epoll.h>

namespace pirate {
#if 0
}   // pacify editor auto-indent
#endif


// -------------------------------------------------------------------------------------------------
//
// Socket: RAII wrapper for network socket.
//
// Socketio "cheat sheet"
//
// Sending TCP data:
//
//   Socket s(PF_INET, SOCK_STREAM);
//   s.connect("127.0.0.0", 1370);      // (dst IP address, port)
//   s.get_zerocopy();                  // optional
//   s.set_pacing_rate(bytes_per_sec);  // optional
//   long nbytes_sent = s.send(buf, maxbytes);
//
// Receiving TCP data from single connection:
//
//   Socket s(PF_INET, SOCK_STREAM);
//   s.set_reuseaddr();
//   s.bind("127.0.0.0", 1370);   // (dst IP address, port)
//   s.listen();
//
//   Socket sd = s.accept();
//   long nbytes_received = s.read(buf, maxbytes);


// Note: Socket is not thread-safe!
// (May be fixed in the future, but nontrivial since std::mutex
// and std::atomic are non-moveable.)
//
// One sanctioned exception: full-duplex use from two threads (one thread
// calling read()-family methods, another calling send()-family methods, on
// the same fd) is currently race-free, because the mutable members the two
// paths touch are disjoint ('eof' for reads, 'connreset' for sends) and the
// rest are immutable after handoff. Receiver's FLAG_ACK back-channel relies
// on this -- see the comment at Receiver::_send_ack before adding any
// mutable state shared between the read and send paths.
struct Socket
{
    int fd = -1;
    bool zerocopy = false;     // set by set_zerocopy(), supplies MSG_ZEROCOPY on future calls to send().
    bool connreset = false;    // set by send() if receiver closes connection, see below.
    bool nonblocking = false;  // set by set_nonblocking(), modifies behavior of read(), send().
    bool eof = false;          // set by read() when connection is closed (EOF).

    // Test-only short-read injection. When reads_are_misbehaving is
    // true, read() and read_with_timeout() truncate the caller-
    // specified count to a log-uniform integer in [1, count) with
    // probability 0.5. The flag itself is plain (non-atomic, non-
    // locked); like the rest of Socket it relies on the caller for
    // cross-thread synchronization (see the "not thread-safe" note
    // above). Intended for testing; never set in production. The RNG
    // samples come from ksgpu::default_rng(), which is per-thread,
    // so two Sockets on different OS threads draw independently.
    bool reads_are_misbehaving = false;

    // For TCP, use (domain,type) = (PF_INET,SOCK_STREAM). See "cheat sheet" above.
    Socket(int domain, int type, int protocol=0);
    Socket() { }
    
    ~Socket() { this->close(); }
    
    void connect(const std::string &ip_addr, uint16_t port);
    void bind(const std::string &ip_addr, uint16_t port);
    void listen(int backlog=128);

    // Non-blocking connect, for callers that must remain responsive (e.g. to a
    // stop flag) while a connection attempt is in progress. Typical use:
    //
    //   sock.start_connect(ip_addr, port);
    //   while (!sock.wait_for_connect(100))   // 100 ms timeout
    //       recheck_stop_flag();
    //
    // start_connect() initiates the TCP handshake and returns immediately.
    // wait_for_connect() waits up to 'timeout_ms' for the handshake to
    // complete: returns true on success, returns false on timeout (call again
    // to keep waiting -- the kernel continues the same handshake), and throws
    // on connection failure. A negative timeout is blocking. On success, the
    // socket is returned to blocking mode (unless set_nonblocking() was
    // called earlier).
    void start_connect(const std::string &ip_addr, uint16_t port);
    bool wait_for_connect(int timeout_ms);

    // noexcept so it's safe to call from the destructor and from
    // move-assignment without bringing down the program if a
    // logging-time allocation fails. Any error from ::close() is
    // best-effort logged to stdout, and logging exceptions are
    // swallowed.
    void close() noexcept;

    // read() returns zero if connection ended (EOF), or if socket is nonblocking and no data is ready.
    // To distinguish these cases, check Socket::eof after read() returns zero.
    long read(void *buf, long maxbytes);

    // read() with timeout. Returns the number of bytes read (possibly
    // zero if the timeout expires before data arrives). Use timeout_ms=0
    // for a single non-blocking attempt (skips the poll, does one
    // recv(MSG_DONTWAIT) in one syscall, returns 0 if no data ready).
    // Use timeout_ms > 0 to poll(POLLIN) up to that long, then a
    // single recv(MSG_DONTWAIT). A negative timeout is blocking
    // (same as read()).
    //
    // On EOF: returns 0 and sets Socket::eof = true. Distinguish
    // "timeout / no-data" (returns 0, eof=false) from "EOF"
    // (returns 0, eof=true) by checking the eof flag.
    long read_with_timeout(void *buf, long count, int timeout_ms);

    // If receiver closes connection, then send() returns zero and sets Socket::connreset = true.
    // If send() is called subsequently (with Socket::connreset == true), then an exception is thrown.
    // This provides a mechanism for the sender to detect a closed connection.
    // Note: send() also returns zero if socket is nonblocking, and is full (e.g. peer reading too slowly).
    long send(const void *buf, long count, int flags=0);

    // send() with timeout. Returns the number of bytes sent (possibly zero if timeout expires).
    // A negative timeout is blocking (same as send()).
    // On connection reset, returns zero and sets Socket::connreset = true.
    long send_with_timeout(const void *buf, long count, int timeout_ms);

    // FIXME in current API, sender's IP address is thrown away!
    Socket accept();
    
    // accept() with timeout. Returns an uninitialized (fd < 0) Socket if timeout expires.
    // A negative timeout is blocking (same as accept()).
    Socket accept(int timeout_ms);

    // General wrappers for getsockopt(), setsockopt()
    void getopt(int level, int optname, void *optval, socklen_t *optlen);
    void setopt(int level, int optname, const void *optval, socklen_t optlen);

    // Specific options
    void set_reuseaddr();    // setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)
    void set_nonblocking();  // fcntl(O_NONBLOCK)
    void set_pacing_rate(double bytes_per_sec);  // setsockopt(SOL_SOCKET, SO_MAX_PACING_RATE)
    void set_zerocopy();     // setsockopt(SOL_SOCKET, SO_ZEROCOPY) + (MSG_ZEROCOPY on future send() calls)

    // Intended for testing. Idempotent. After this returns, subsequent
    // read() / read_with_timeout() calls on this Socket may return
    // short -- with probability 0.5, the caller-specified count is
    // truncated to a log-uniform integer in [1, count). Samples come
    // from ksgpu::default_rng() (per-thread).
    void set_misbehaving_reads();

    // Socket is noncopyable but moveable (can always do shared_ptr<Socket> to avoid copies).

    Socket(const Socket &) = delete;
    Socket &operator=(const Socket &) = delete;

    Socket(Socket &&s) noexcept;
    Socket &operator=(Socket &&s) noexcept;

private:
    // Helper for read() / read_with_timeout(). Called only when
    // reads_are_misbehaving == true. Returns the possibly-reduced
    // maxbytes to use.
    long _misbehave_maxbytes(long maxbytes);
};


// -------------------------------------------------------------------------------------------------
//
// Epoll: RAII wrapper for Linux epoll (I/O event notification for multiple file descriptors).
//
// Quick refresher on epoll:
//
//   - epoll is Linux's scalable I/O multiplexing mechanism (like select/poll but O(1) not O(n)).
//   - An epoll instance monitors a set of fds, and reports which fds are "ready" for I/O.
//   - For each fd, caller specifies events of interest (EPOLLIN, EPOLLOUT, etc.)
//   - For each fd, caller also specifies opaque "context" (e.g. pointer to connection object).
//   - When wait() returns, caller iterates over ready fds, using context to dispatch I/O.
//
// Basic usage:
//
//   Epoll ep;
//   struct epoll_event ev;
//   ev.events = EPOLLIN;              // interested in "ready to read"
//   ev.data.ptr = my_connection_ptr;  // opaque context, "replayed" by wait()
//   ep.add_fd(socket_fd, ev);
//
//   while (...) {
//       int n = ep.wait();  // blocks until event (or use timeout)
//       for (int i = 0; i < n; i++) {
//           MyConnection *c = (MyConnection *) ep.events[i].data.ptr;
//           if (ep.events[i].events & EPOLLIN)
//               c->handle_read();
//       }
//   }
//
// The 'struct epoll_event' (passed to add_fd, populated by wait) looks like:
//
//   struct epoll_event {
//       uint32_t events;   // bitmask: requested events (add_fd) or occurred events (wait)
//       union {            // opaque context, specified by caller, replayed by wait()
//           void     *ptr;
//           int       fd;
//           uint32_t  u32;
//           uint64_t  u64;
//       } data;
//   };
//
// Common event flags (see 'man epoll' for full list):
//
//   EPOLLIN      fd is ready for read()
//   EPOLLOUT     fd is ready for write()
//   EPOLLRDHUP   peer closed connection (or shutdown write half)
//   EPOLLHUP     hangup (always monitored, even if not requested)
//   EPOLLERR     error condition (always monitored, even if not requested)
//   EPOLLET      edge-triggered mode (default is level-triggered)


struct Epoll
{
    int epfd = -1;

    // Events returned by wait() are stored here.
    // Note that wait() returns the number of events (which is <= events.size()).
    std::vector<epoll_event> events;

    // If constructor is called with initialize=false, then Epoll::initialize() must be called later.
    Epoll(bool initialize=true, bool close_on_exec=false);
    ~Epoll() { this->close(); }

    void add_fd(int fd, struct epoll_event &ev);
    void delete_fd(int fd);

    // Returns number of events (or zero, if the timeout expires or a signal interrupts the call).
    // Negative timeout means "blocking". Zero timeout is nonblocking.
    int wait(int timeout_ms=-1);

    void initialize(bool close_on_exec=false);
    void close();
        
    // The Epoll class is noncopyable, but if copy semantics are needed, you can do
    //   shared_ptr<Epoll> ep = make_shared<Epoll> ();
    
    Epoll(const Epoll &) = delete;
    Epoll &operator=(const Epoll &) = delete;
};


// Parse "ip:port" string into separate ip_addr and port.
// Throws runtime_error on invalid format.
void parse_ip_address(const std::string &address, std::string &ip_addr, uint16_t &port);


// Returns true if 'host' is a loopback host: IPv4 127.0.0.0/8, IPv6 "::1"
// (with or without brackets), or the hostname "localhost". 'host' is the host
// portion only (no ":port"); use parse_ip_address() first to split.
bool is_loopback_address(const std::string &host);


// Hides INFO messages from the gRPC library, for the whole process. They are mostly noise (e.g.
// "Got goaway", when a server stops). Warnings and errors are still shown. The first call prints
// a message saying so, and later calls do nothing.
//
// If the environment variable GRPC_VERBOSITY is set, then this function does nothing, and gRPC
// uses the level in the variable. (To see the INFO messages, set GRPC_VERBOSITY=INFO.)
//
// Called by the constructor of every gRPC client/server class, in C++ and python.
void silence_grpc_info();


}  // namespace pirate

#endif // _PIRATE_NETWORK_UTILS_HPP

