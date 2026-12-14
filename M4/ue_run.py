"""Run Python in the open UE editor (unicast variant of UE remote execution;
loopback here has no MULTICAST flag so stock discovery can't work).
usage: ue_run.py <file.py>  |  ue_run.py -c "<statement>" """
import socket, json, uuid, time, sys
ID = str(uuid.uuid4()); UE = ('127.0.0.1', 6766)
def msg(t, dest=None, data=None):
    m = {'version': 1, 'magic': 'ue_py', 'type': t, 'source': ID}
    if dest: m['dest'] = dest
    if data is not None: m['data'] = data
    return json.dumps(m).encode()
rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
rx.bind(('0.0.0.0', 6766))
rx.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton('239.0.0.1') + socket.inet_aton('127.0.0.1'))
rx.settimeout(0.5)
tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
node = None
for _ in range(10):
    tx.sendto(msg('ping'), UE)
    try:
        while True:
            d = json.loads(rx.recv(65535))
            if d.get('type') == 'pong' and d.get('dest') == ID: node = d['source']; break
    except socket.timeout: pass
    if node: break
if not node: print('NO UE NODE'); sys.exit(2)
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(('127.0.0.1', 0)); srv.listen(1); port = srv.getsockname()[1]
tx.sendto(msg('open_connection', node, {'command_ip': '127.0.0.1', 'command_port': port}), UE)
srv.settimeout(10); conn, _ = srv.accept(); conn.settimeout(None)
if sys.argv[1] == '-c':
    cmd, mode = sys.argv[2], 'ExecuteStatement'
else:   # run each file in a fresh namespace so no stale UObject refs linger between calls
    cmd, mode = f"exec(compile(open({sys.argv[1]!r}).read(), {sys.argv[1]!r}, 'exec'), {{'__name__': '__main__'}})", 'ExecuteFile'
conn.sendall(msg('command', node, {'command': cmd, 'unattended': True, 'exec_mode': mode}))
buf = b''
while True:
    part = conn.recv(1 << 20)
    if not part: break
    buf += part
    try: res = json.loads(buf); break
    except ValueError: continue
data = res.get('data', {}) if 'res' in dir() else {'success': False, 'result': 'connection closed (editor busy or crashed)'}
for o in data.get('output', []): print(o.get('output', '').rstrip())
print('SUCCESS' if data.get('success') else f"FAILED: {data.get('result')}")
tx.sendto(msg('close_connection', node), UE); conn.close()
