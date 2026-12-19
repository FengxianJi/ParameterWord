"""Loopback-only login-node relay via one authorized Slurm step."""
import base64
import http.client
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock,Thread

def remote():
    for line in sys.stdin:
        method,path,encoded=json.loads(line)
        c=http.client.HTTPConnection('127.0.0.1',7860,timeout=900)
        try:
            c.request(method,path,body=base64.b64decode(encoded),headers={'Content-Type':'application/json'})
            r=c.getresponse()
            data=[r.status,r.getheader('Content-Type'),base64.b64encode(r.read()).decode()]
        except OSError:
            data=[502,'application/json','e30=']
        finally:
            c.close()
        print(json.dumps(data),flush=True)

class Relay(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get('Host') not in ('127.0.0.1:17865','localhost:17865') or not self.path.startswith('/'):
            return self.send_error(403)
        if self.command=='POST' and self.headers.get_content_type()!='application/json':
            return self.send_error(415)
        size=int(self.headers.get('Content-Length',0))
        if not 0<=size<=131072:return self.send_error(413)
        encoded=base64.b64encode(self.rfile.read(size)).decode()
        with lock:
            child.stdin.write(json.dumps([self.command,self.path,encoded])+'\n')
            child.stdin.flush()
            line=child.stdout.readline()
        if not line:return self.send_error(503)
        status,mime,encoded=json.loads(line)
        body=base64.b64decode(encoded)
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    do_POST=do_GET

if __name__=='__main__':
    if sys.argv[1]=='worker':
        remote()
    else:
        lock=Lock()
        srv=ThreadingHTTPServer(('127.0.0.1',17865),Relay)
        child=subprocess.Popen(['srun','--jobid='+str(int(sys.argv[1])),'--overlap','-N1','-n1','-c1',
                                'python3','-u',str(Path(__file__).resolve()),'worker'],
                               stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        Thread(target=lambda:(child.wait(),srv.shutdown()),daemon=True).start()
        try:srv.serve_forever()
        finally:child.stdin.close();srv.server_close()
