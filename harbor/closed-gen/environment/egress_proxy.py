"""CONNECT-only egress proxy. Logs hosts, never HTTP payloads or credentials."""
import argparse
import ipaddress
import select
import socket
import socketserver
import time
from urllib.parse import urlsplit

# Codex (ChatGPT login) + Claude Code inference. Add a host only after seeing it DENIED in the log.
ALLOWED_HOSTS = frozenset({'chatgpt.com', 'auth.openai.com', 'api.openai.com', 'api.anthropic.com'})
LOG = '/proxy-logs/egress.log'


def log(line):
    print(line, flush=True)
    try:
        with open(LOG, 'a') as stream:
            stream.write(time.strftime('%Y-%m-%dT%H:%M:%SZ ', time.gmtime()) + line + '\n')
    except OSError:
        pass


def destination(request_line):
    method, target, protocol = request_line.split()
    parsed = urlsplit('//'+target)
    if (method != 'CONNECT' or protocol not in ('HTTP/1.0','HTTP/1.1')
            or parsed.hostname not in ALLOWED_HOSTS or parsed.port != 443
            or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment):
        raise ValueError('Only allowed inference/authentication hosts on TLS port 443')
    return parsed.hostname, parsed.port


def connect_public(host, port):
    for family, kind, proto, _, address in socket.getaddrinfo(host,port,type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(address[0]).is_global:
            continue
        connection=socket.socket(family,kind,proto)
        connection.settimeout(15)
        try:
            connection.connect(address)
            return connection
        except OSError:
            connection.close()
    raise OSError('No reachable public address for allowed host')


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        client=self.request
        client.settimeout(15)
        header=b''
        while b'\r\n\r\n' not in header:
            part=client.recv(4096)
            if not part or len(header)+len(part)>16384:
                return
            header+=part
        try:
            host,port=destination(header.split(b'\r\n',1)[0].decode('ascii'))
        except (ValueError,UnicodeError):
            # Host name only (never payloads), so the minimum allowlist can be read off the log.
            target=header.split(b'\r\n',1)[0].split(b' ')
            log('DENY '+(target[1].decode('ascii','replace')[:200] if len(target)>1 else '?'))
            client.sendall(b'HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n')
            return
        log('CONNECT '+host)
        try:
            upstream=connect_public(host,port)
        except OSError:
            client.sendall(b'HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n')
            return
        with upstream:
            client.sendall(b'HTTP/1.1 200 Connection Established\r\n\r\n')
            trailing=header.split(b'\r\n\r\n',1)[1]
            if trailing:
                upstream.sendall(trailing)
            client.settimeout(60)
            upstream.settimeout(60)
            deadline=time.monotonic()+900
            while time.monotonic()<deadline:
                readable,_,_=select.select([client,upstream],[],[],30)
                for source in readable:
                    try:
                        data=source.recv(65536)
                        if not data:
                            return
                        (upstream if source is client else client).sendall(data)
                    except OSError:
                        return


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=3128)
    args=parser.parse_args()
    with Server(('0.0.0.0',args.port),Handler) as server:
        server.serve_forever()
