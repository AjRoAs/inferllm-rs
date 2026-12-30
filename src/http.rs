//! The part of HTTP/1.1 that the server needs: requests with a body, answers of known length and
//! answers in chunks, over connections that stay open. Whatever is ambiguous closes the connection.

use std::io::{self, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const MAX_HEAD: usize = 64 << 10;
const MAX_HEADERS: usize = 100;
const MAX_BODY: usize = 32 << 20;
/// For a whole request to arrive once it has started, and for the client to take what is written.
const PATIENCE: Duration = Duration::from_secs(30);
/// How long a connection stays open without requests.
const IDLE: Duration = Duration::from_secs(75);

pub struct Request {
    pub method: String,
    /// Without what follows `?`.
    pub path: String,
    /// What follows `?`, as it came.
    pub query: String,
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// Whether the connection goes on after the answer.
    pub keep: bool,
    /// HTTP/1.1, whose clients understand chunks.
    chunks: bool,
}

impl Request {
    /// The value of a header by its name in lowercase, if it is there once.
    pub fn header(&self, name: &str) -> Option<&str> {
        let mut all = self.headers.iter().filter(|(n, _)| n == name);
        all.next().filter(|_| all.next().is_none()).map(|(_, v)| v.as_str())
    }
    pub fn has(&self, name: &str) -> bool {
        self.headers.iter().any(|(n, _)| n == name)
    }
}

/// Why a request could not be read.
pub enum Bad {
    /// The client left or was silent.
    Gone,
    /// To answer with this status and close.
    Status(u16, &'static str),
}

impl From<io::Error> for Bad {
    fn from(_: io::Error) -> Bad {
        Bad::Gone
    }
}

type Got<T> = Result<T, Bad>;

pub struct Connection {
    stream: TcpStream,
    /// Bytes that came and have not been used.
    buffer: Vec<u8>,
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

impl Connection {
    pub fn new(stream: TcpStream) -> io::Result<Connection> {
        // Tokens are short and must go out at once.
        stream.set_nodelay(true)?;
        stream.set_write_timeout(Some(PATIENCE))?;
        Ok(Connection { stream, buffer: Vec::new() })
    }

    /// Waits for more bytes until `end`.
    fn fill(&mut self, end: Instant) -> Got<()> {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Bad::Status(408, "the request took too long"));
        }
        self.stream.set_read_timeout(Some(left))?;
        let mut part = [0; 16 << 10];
        match self.stream.read(&mut part) {
            Ok(0) => Err(Bad::Gone),
            Ok(n) => {
                self.buffer.extend_from_slice(&part[..n]);
                Ok(())
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(()),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                Err(Bad::Status(408, "the request took too long"))
            }
            Err(_) => Err(Bad::Gone),
        }
    }

    /// The next request.
    pub fn read(&mut self) -> Got<Request> {
        if self.buffer.is_empty() {
            match self.fill(Instant::now() + IDLE) {
                Err(Bad::Status(..)) => return Err(Bad::Gone),
                other => other?,
            }
        }
        let end = Instant::now() + PATIENCE;
        let (mut request, used) = loop {
            if let Some(found) = parse(&self.buffer)? {
                break found;
            }
            if self.buffer.len() > MAX_HEAD {
                return Err(Bad::Status(431, "the headers are too long"));
            }
            self.fill(end)?;
        };
        self.buffer.drain(..used);

        let length = request.header("content-length").map(str::to_string);
        let chunked = request.has("transfer-encoding");
        if chunked && !request.header("transfer-encoding").is_some_and(|v| v.eq_ignore_ascii_case("chunked")) {
            return Err(Bad::Status(501, "only the chunked encoding is known"));
        }
        // Two lengths, or a length and chunks, can hide a second request.
        if request.has("content-length") && (length.is_none() || chunked) {
            return Err(Bad::Status(400, "more than one length"));
        }
        let length = match length {
            None => 0,
            Some(v) if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) => {
                v.parse().unwrap_or(usize::MAX)
            }
            Some(_) => return Err(Bad::Status(400, "content-length is not a number")),
        };
        if length > MAX_BODY {
            return Err(Bad::Status(413, "the body is too long"));
        }
        let waits = request.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue"));
        if waits && self.buffer.is_empty() && (length > 0 || chunked) {
            self.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        request.body = if chunked { self.chunks(end)? } else { self.take(length, end)? };
        Ok(request)
    }

    fn take(&mut self, n: usize, end: Instant) -> Got<Vec<u8>> {
        while self.buffer.len() < n {
            self.fill(end)?;
        }
        Ok(self.buffer.drain(..n).collect())
    }

    /// A line without its end.
    fn line(&mut self, end: Instant) -> Got<Vec<u8>> {
        loop {
            if let Some(n) = self.buffer.windows(2).position(|w| w == b"\r\n") {
                let mut line = self.take(n + 2, end)?;
                line.truncate(n);
                return Ok(line);
            }
            if self.buffer.len() > MAX_HEAD {
                return Err(Bad::Status(400, "a chunk without a size"));
            }
            self.fill(end)?;
        }
    }

    fn chunks(&mut self, end: Instant) -> Got<Vec<u8>> {
        let mut body = Vec::new();
        loop {
            let line = self.line(end)?;
            let digits = line.split(|&b| b == b';').next().unwrap_or_default().trim_ascii();
            let size = std::str::from_utf8(digits).ok();
            let size = size.filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()));
            let size = size.and_then(|s| usize::from_str_radix(s, 16).ok());
            let size = size.ok_or(Bad::Status(400, "a chunk without a size"))?;
            if size > MAX_BODY - body.len() {
                return Err(Bad::Status(413, "the body is too long"));
            }
            if size == 0 {
                // Headers after the body, which nobody here reads.
                for _ in 0..MAX_HEADERS {
                    if self.line(end)?.is_empty() {
                        return Ok(body);
                    }
                }
                return Err(Bad::Status(431, "too many headers"));
            }
            body.extend(self.take(size, end)?);
            if self.take(2, end)? != b"\r\n" {
                return Err(Bad::Status(400, "a chunk longer than its size"));
            }
        }
    }

    /// Whether the client has closed the connection.
    pub fn gone(&self) -> bool {
        if self.stream.set_nonblocking(true).is_err() {
            return true;
        }
        let gone = match self.stream.peek(&mut [0]) {
            Ok(n) => n == 0,
            Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
        };
        self.stream.set_nonblocking(false).is_err() || gone
    }

    fn head(&self, status: u16, headers: &[(&str, &str)], keep: bool) -> String {
        let mut head = format!("HTTP/1.1 {status} {}\r\n", reason(status));
        for (name, value) in headers {
            head += &format!("{name}: {value}\r\n");
        }
        if !keep {
            head += "Connection: close\r\n";
        }
        head
    }

    /// Answers with a whole body.
    pub fn answer(&mut self, status: u16, headers: &[(&str, &str)], body: &[u8], keep: bool) -> io::Result<()> {
        let mut out = self.head(status, headers, keep);
        if status != 204 {
            out += &format!("Content-Length: {}\r\n", body.len());
        }
        let mut out = (out + "\r\n").into_bytes();
        out.extend_from_slice(body);
        self.stream.write_all(&out)
    }

    /// Starts an answer whose length is not known. For an old client it ends with the connection.
    pub fn start(&mut self, request: &Request, headers: &[(&str, &str)]) -> io::Result<Chunks<'_>> {
        let mut head = self.head(200, headers, request.keep);
        if request.chunks {
            head += "Transfer-Encoding: chunked\r\n";
        }
        self.stream.write_all((head + "\r\n").as_bytes())?;
        Ok(Chunks { connection: self, chunked: request.chunks })
    }

    /// Says goodbye to a client that may still be sending: closing at once could lose the answer.
    pub fn close(mut self) {
        let _ = self.stream.shutdown(std::net::Shutdown::Write);
        let _ = self.stream.set_read_timeout(Some(Duration::from_millis(500)));
        let (end, mut part) = (Instant::now() + Duration::from_secs(2), [0; 16 << 10]);
        while Instant::now() < end && matches!(self.stream.read(&mut part), Ok(n) if n > 0) {}
    }
}

pub struct Chunks<'a> {
    connection: &'a mut Connection,
    chunked: bool,
}

impl Chunks<'_> {
    pub fn send(&mut self, text: &str) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let stream = &mut self.connection.stream;
        if self.chunked {
            stream.write_all(format!("{:x}\r\n{text}\r\n", text.len()).as_bytes())
        } else {
            stream.write_all(text.as_bytes())
        }
    }
    pub fn gone(&self) -> bool {
        self.connection.gone()
    }
    pub fn end(self) -> io::Result<()> {
        if self.chunked { self.connection.stream.write_all(b"0\r\n\r\n") } else { Ok(()) }
    }
}

/// The request line and the headers, if they are all there, and how many bytes they take.
fn parse(bytes: &[u8]) -> Got<Option<(Request, usize)>> {
    let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut head = httparse::Request::new(&mut headers);
    let used = match head.parse(bytes) {
        Ok(httparse::Status::Complete(n)) if n > MAX_HEAD => return Err(Bad::Status(431, "the headers are too long")),
        Ok(httparse::Status::Complete(n)) => n,
        Ok(httparse::Status::Partial) => return Ok(None),
        Err(httparse::Error::TooManyHeaders) => return Err(Bad::Status(431, "too many headers")),
        Err(_) => return Err(Bad::Status(400, "not an HTTP request")),
    };
    let text = |v: &[u8]| String::from_utf8_lossy(v).trim().to_string();
    let named = |h: &httparse::Header| (h.name.to_ascii_lowercase(), text(h.value));
    let headers: Vec<_> = head.headers.iter().map(named).collect();
    let path = head.path.unwrap_or("/");
    let (path, query) = path.split_once('?').unwrap_or((path, ""));
    let current = head.version == Some(1);
    let close = |(n, v): &(String, String)| {
        n == "connection" && v.split(',').any(|v| v.trim().eq_ignore_ascii_case("close"))
    };
    let request = Request {
        method: head.method.unwrap_or_default().into(),
        path: path.into(),
        query: query.into(),
        keep: current && !headers.iter().any(close),
        headers,
        body: Vec::new(),
        chunks: current,
    };
    Ok(Some((request, used)))
}
