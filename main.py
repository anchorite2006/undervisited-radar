import json,math,os,sys
L=math.log1p;G=math.log
W=[-5.97717,1.14053,0.67232,0.60584,-0.29858,0.53610,-1.44849,-0.61046,-0.57291,0.40114,0.31560,-0.19830,0.47403,0.26853,-0.26718,0.52609,0.38472,1.49214,1.23969,0.03277,0.76570,0.57881,0.87062,-0.96715]
M=[4.56844,4.08446,0.25666,0.83596,0.76694,1.96346,0.93552,3.65169,0.05247,0.69493,0.08003,2.46681,0.39871,0.08387,0.12731,0.48398,1.22783,0.82525,0.39140,0.02624,8.06029,0.07501,1.22498]
S=[1.66316,1.92690,0.83224,1.42678,1.43108,1.90810,0.79155,1.48091,0.02985,0.38741,0.11300,0.51077,0.48963,0.27719,0.33332,1.56321,2.84087,0.81603,0.48806,0.11414,1.31499,0.55670,2.32045]
def md(a):
 s=sorted(a);n=len(s);m=n//2
 return s[m] if n&1 else (s[m-1]+s[m])/2
def ols(x,y):
 n=len(x);a=sum(x);b=sum(y);c=sum(v*v for v in x);e=sum(u*v for u,v in zip(x,y));d=n*c-a*a
 return (n*e-a*b)/d if d else 0.0
def sig(z):
 return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
def feats(g):
 d=[float(v) for v in g["daily_visits"]];n=len(d)
 nz=sum(v>0 for v in d);pz=[v for v in d if v>0]
 mn=md(pz) if pz else 1.0
 w=[min(v,4*mn) for v in d];y=[L(v) for v in w]
 r3=md(d[-3:]);r7=md(d[-7:]);h=n//2
 gl=G((sum(w[h:])+30)/(sum(w[:h])+30))
 mx=max(d);s2=sorted(d)[-2] if n>1 else 1.0
 if s2<=0:s2=1.0
 v=g["visits"];ix=[i for i,t in enumerate(d) if t>0]
 sn=ols(ix,[y[i] for i in ix])*7 if len(ix)>2 else 0.0
 x=[L(r3),L(r7),md([(y[j]-y[i])/(j-i) for i in range(n) for j in range(i+1,n)])*7 if n>1 else 0.0,ols(range(n),y)*7,gl,L(mx/(md(d)+1)),L(mx/s2),L(g["days_since_release"]),g.get("favorites",0)/v if v else 0.0,g["avg_session_min"]/20,L(r3/max(1,(100000-v)/30)),L(nz),1.0 if gl>G(1.5) else 0.0,1.0 if gl<G(.7) else 0.0,1.0 if nz<=4 else 0.0,G((r3+1)/(r7+1)),ols(range(7),y[-7:])*7 if n>6 else 0.0,L(d[-1]/(r3+1)),1.0 if d.index(mx)>=n-3 else 0.0,d[-3:].count(0)/len(d[-3:]),L(v),sn,G((r3+1)/(md(d[:7])+1))]
 z=W[0]+sum(W[i+1]*(x[i]-M[i])/S[i] for i in range(23))
 return sig(z),r3
def solve(inp,outp):
 snap=json.load(open(inp));games=snap.get("games") or []
 if not games:
  json.dump({"ranked":[]},open(outp,"w"));return
 lgs=[]
 for g in games:
  d=[float(v) for v in g["daily_visits"]];h=len(d)//2
  lgs.append(G((sum(d[h:])+30)/(sum(d[:h])+30)))
 m=md(lgs)
 if m<-0.06:k=0;q=False
 elif m>=0.14:k=10;q=False
 elif m>=0.03:k=6;q=False
 else:k=2;q=True
 sc=[]
 for g in games:
  v=g["visits"]
  if v>=25000:continue
  p,r3=feats(g)
  c=min(1,r3*30/(100000-v)) if q else 1.0
  sc.append((g["id"],p*c*c if q else p))
 sc.sort(key=lambda t:(-t[1],t[0]))
 json.dump({"ranked":[i for i,_ in sc[:k]]},open(outp,"w"))
if len(sys.argv)>2:
 solve(sys.argv[1],sys.argv[2])
else:
 os.makedirs("/output",exist_ok=True)
 for f in sorted(os.listdir("/input")):
  if f.endswith(".in"):solve("/input/"+f,"/output/"+f[:-3]+".out")
