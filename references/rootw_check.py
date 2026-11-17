import struct
def obj(fn):
    d=open(fn,'rb').read();p=100
    for _ in range(200):
        if p>=len(d): break
        nb,ver,ol,dt,kl,cyc=struct.unpack('>ihiihh',d[p:p+18])
        if nb<=0: break
        off=18+(16 if ver>1000 else 8)
        n=d[p+off];cn=d[p+off+1:p+off+1+n]
        if cn==b'TTree': return d[p+kl:p+nb]
        p+=nb
a,b=obj('ref.root'),obj('mine.root'); print('lengths',len(a),len(b))
diff=[k for k in range(min(len(a),len(b))) if a[k]!=b[k]]; print('differing bytes',len(diff),diff[:40])
