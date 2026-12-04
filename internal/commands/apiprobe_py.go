package commands

// apiProbePy is the oracle's in-container API probe (Python stdin script).
// It handles API key, served name, root path, TLS/mTLS, Unix socket,
// --config and listener ownership exactly as spark-pair-setup.sh does.
// The Go port executes it via docker exec with a base64 wrapper so argv
// stays single-line (validateExec-safe).
const apiProbePy = `import argparse
import hmac
import http.client
import ipaddress
import json
import os
import pathlib
import re
import signal
import socket
import ssl
import struct
import sys
import tempfile
import time
import urllib.parse


def expired(signum, frame):
    """Interrupt an attempt when its wall-clock budget expires.

    Args:
        signum (int): Delivered timer signal.
        frame (types.FrameType | None): Interrupted Python frame.

    Raises:
        TimeoutError: The probe deadline expired.
    """
    raise TimeoutError('probe deadline exceeded')


def owns_connection(sock, uds):
    """Check that this container owns the server side of this exact connection.

    Args:
        sock (socket.socket): Connected probe socket.
        uds (str | None): Effective Unix socket path.

    Returns:
        bool: Whether the server socket belongs to this PID namespace.
    """
    inodes = set()
    if uds:
        pid, _, _ = struct.unpack(
            '3i', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
        return pid > 0 and (pathlib.Path('/proc') / str(pid)).exists()
    else:
        address, port = sock.getpeername()[:2]
        client_address, client_port = sock.getsockname()[:2]
        ip = ipaddress.ip_address(address.split('%')[0])
        family = socket.AF_INET if ip.version == 4 else socket.AF_INET6
        table = pathlib.Path('/proc/net/tcp' if ip.version == 4 else '/proc/net/tcp6')
        for line in table.read_text().splitlines()[1:]:
            fields = line.split()
            host, number = fields[1].split(':')
            remote, remote_port = fields[2].split(':')
            if (
                fields[3] != '01'
                or int(number, 16) != port
                or int(remote_port, 16) != client_port
            ):
                continue
            packed = b''.join(
                bytes.fromhex(host[i : i + 8])[::-1] for i in range(0, len(host), 8)
            )
            bound = ipaddress.ip_address(socket.inet_ntop(family, packed))
            packed = b''.join(
                bytes.fromhex(remote[i : i + 8])[::-1] for i in range(0, len(remote), 8)
            )
            if (
                bound == ip
                and socket.inet_ntop(family, packed) == client_address.split('%')[0]
            ):
                inodes.add(fields[9])
    sockets = {'socket:[' + inode + ']' for inode in inodes}
    for fd in pathlib.Path('/proc').glob('[0-9]*/fd/*'):
        try:
            if os.readlink(fd) in sockets:
                return True
        except (FileNotFoundError, PermissionError):
            pass
    return False


try:
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, float(sys.argv[1]))
    model = sys.argv[2]
    flags = sys.argv[3:]
    client = json.load(sys.stdin)
    # Both servers give explicit CLI values precedence over YAML. Our launchers
    # explicitly supply host/port; unrelated serving flags remain untouched.
    parser = argparse.ArgumentParser(
        allow_abbrev=False, argument_default=argparse.SUPPRESS
    )
    names = (
        'config',
        'host',
        'port',
        'uds',
        'model',
        'model-path',
        'root-path',
        'fastapi-root-path',
        'ssl-certfile',
    )
    for name in names:
        parser.add_argument('--' + name)
    for name in ('api-key', 'served-model-name'):
        parser.add_argument('--' + name, nargs='+')
    normalized = [
        a.partition('=')[0].replace('_', '-')
        + ('=' + a.partition('=')[2] if '=' in a else '')
        if a.startswith('--')
        else a
        for a in flags
    ]
    args = vars(parser.parse_known_args(normalized)[0])
    config = {}
    if args.get('config'):
        import yaml

        try:
            config = yaml.safe_load(pathlib.Path(args['config']).read_text()) or {}
        except yaml.YAMLError:
            raise ValueError('invalid serving YAML') from None
        if not isinstance(config, dict):
            raise ValueError('serving config must be a mapping')
        config = {key.replace('-', '_'): value for key, value in config.items()}
    config.update(args)
    host = config.get('host') or '0.0.0.0'
    host = {'0.0.0.0': '127.0.0.1', '::': '::1'}.get(host, host)
    port = int(config.get('port', 8000))
    uds = config.get('uds')
    service = os.environ.get('SPARK_PROBE_SERVICE')
    model = config.get('served_model_name') or (
        args.get('model_path', model) if service == 'sglang' else model
    )
    if isinstance(model, list):
        model = model[0]
    key = config.get('api_key') or (
        os.environ.get('VLLM_API_KEY')
        if os.environ.get('SPARK_PROBE_SERVICE') == 'vllm'
        else None
    )
    if isinstance(key, list):
        key = key[0]
    root = '' if service == 'sglang' else config.get('root_path') or config.get('fastapi_root_path') or ''
    context = None
    certificate = config.get('ssl_certfile')
    if certificate:
        context = ssl.create_default_context(cafile=certificate)
        context.check_hostname = (
            False  # Identity is the exact configured leaf certificate below.
        )
        context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        leaf = re.search(
            r'-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----',
            pathlib.Path(certificate).read_text(),
            re.S,
        ).group()
        expected = ssl.PEM_cert_to_DER_cert(leaf)
        if client:
            with tempfile.TemporaryDirectory(prefix='spark-api-client-') as directory:
                for name, content in client.items():
                    path = pathlib.Path(directory) / name
                    path.write_text(content)
                    path.chmod(0o600)
                context.load_cert_chain(
                    str(pathlib.Path(directory) / 'cert'),
                    str(pathlib.Path(directory) / 'key'),
                )
    if uds:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(float(sys.argv[1]))
        sock.connect(uds)
    else:
        sock = socket.create_connection((host, port), timeout=float(sys.argv[1]))
    if context:
        sock = context.wrap_socket(sock, server_hostname=host)
        if not hmac.compare_digest(sock.getpeercert(binary_form=True), expected):
            raise ssl.SSLError('server certificate changed')
    # A partial request wakes deferred accepts without releasing authentication.
    # Match the accepted four-tuple, including when other listeners use SO_REUSEPORT.
    path = urllib.parse.quote(root.rstrip('/') + '/v1/models', safe='/%')
    sock.sendall(('GET ' + path + ' HTTP/1.1\r\n').encode('ascii'))
    end = time.monotonic() + float(sys.argv[1])
    while not owns_connection(sock, uds):
        if time.monotonic() >= end:
            raise OSError('endpoint connection does not belong to this head')
        time.sleep(0.01)
    authority = ('[' + host + ']' if ':' in host else host) + ':' + str(port)
    headers = 'Host: ' + authority + '\r\nConnection: close\r\n'
    if key:
        if any(c in key for c in '\r\n'):
            raise ValueError('invalid API key header')
        headers += 'Authorization: Bearer ' + key + '\r\n'
    sock.sendall((headers + '\r\n').encode('latin1'))
    response = http.client.HTTPResponse(sock)
    response.begin()
    payload = response.read(4 * 1024 * 1024)
    if response.status != 200 or not any(
        row.get('id') == model for row in json.loads(payload).get('data', [])
    ):
        raise OSError('endpoint has not returned the expected model')
    sock.close()
except (
    OSError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
    http.client.HTTPException,
) as error:
    print(type(error).__name__ + ': ' + str(error), file=sys.stderr)
    sys.exit(1)
`
