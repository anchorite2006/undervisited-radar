import json,math,os,sys
from statistics import median
W=[-5.977165,1.140533,.672319,.605839,-.298585,.536101,-1.448493,-.610458,-.572915,.401145,.315601,-.198298,.474031,.268529,-.267179,.526093,.384718,1.492138,1.23969,.032775,.765704,.578813,.870619,-.967155]
M=[4.568441,4.084461,.256657,.835955,.766944,1.96346,.935519,3.651685,.052467,.694935,.080035,2.46681,.39871,.083871,.127312,.48398,1.227834,.825249,.391398,.026237,8.060291,.075006,1.224977]
S=[1.663157,1.926898,.832239,1.426777,1.431078,1.908098,.791553,1.480906,.029847,.387407,.113003,.510765,.489633,.277194,.333322,1.563211,2.84087,.816026,.488063,.114137,1.31499,.556701,2.320452]
L15=math.log(1.5);L07=math.log(.7)
def ols(xs,ys):
 n=len(xs);sx=sum(xs);sy=sum(ys);sxx=sum(x*x for x in xs);sxy=sum(x*y for x,y in zip(xs,ys));q=n*sxx-sx*sx
 return (n*sxy-sx*sy)/q if q else 0.0
def feats(g):
 d=[float(x) for x in g["daily_visits"]];n=len(d);v=g["visits"]
 nz=sum(x>0 for x in d);pz=sorted(x for x in d if x>0);mz=median(pz) if pz else 1.0
 w=[min(x,4*mz) for x in d];lw=[math.log1p(x) for x in w]
 r3=median(d[-3:]);r7=median(d[-7:]);h=n//2
 pr=sorted((lw[j]-lw[i])/(j-i) for i in range(n) for j in range(i+1,n))
 ts=median(pr)*7 if pr else 0.0
 lg=math.log((sum(w[h:])+30)/(sum(w[:h])+30));mx=max(d);s2=sorted(d)[-2] if n>=2 else 1.0
 xi=[i for i,x in enumerate(d) if x>0]
 sn=ols(xi,[lw[i] for i in xi])*7 if len(xi)>=3 else 0.0
 ea=median(d[:7]) if n>=7 else median(d)
 return [math.log1p(r3),math.log1p(r7),ts,ols(range(n),lw)*7,lg,math.log1p(mx/(median(d)+1)),math.log1p(mx/max(1.0,s2)),math.log1p(g["days_since_release"]),g["favorites"]/v if v else 0.0,g["avg_session_min"]/20,math.log1p(r3/max(1,(100000-v)/30)),math.log1p(nz),1.0 if lg>L15 else 0.0,1.0 if lg<L07 else 0.0,1.0 if nz<=4 else 0.0,math.log((r3+1)/(r7+1)),ols(range(7),[math.log1p(x) for x in w[-7:]])*7 if n>=7 else 0.0,math.log1p(d[-1]/(r3+1)),1.0 if d.index(mx)>=n-3 else 0.0,sum(x==0 for x in d[-3:])/len(d[-3:]),math.log1p(v),sn,math.log((r3+1)/(ea+1))],r3
def solve(data):
 gs=data.get("games",[])
 if not gs:return []
 lg=[]
 for g in gs:
  d=[float(x) for x in g["daily_visits"]];h=len(d)//2
  lg.append(math.log((sum(d[h:])+30)/(sum(d[:h])+30)))
 m=median(lg)
 if m<-.06:return []
 k=10 if m>=.14 else 6 if m>=.03 else 2
 q=m<.03;sc=[]
 for g in gs:
  v=g["visits"]
  if v>=25000:continue
  x,r3=feats(g);z=W[0]+sum(W[i+1]*(x[i]-M[i])/S[i] for i in range(23))
  p=1/(1+math.exp(-z));s=p*(min(1,r3*30/(100000-v))**2) if q else p
  sc.append((-s,g["id"]))
 sc.sort();return [i for _,i in sc[:k]]
def run(a,b):
 with open(a) as f:data=json.load(f)
 with open(b,"w") as f:json.dump({"ranked":solve(data)},f)
if len(sys.argv)>2:run(sys.argv[1],sys.argv[2])
else:
 for n in sorted(os.listdir("/input")):
  if n.endswith(".in"):run("/input/"+n,"/output/"+n[:-3]+".out")
