import numpy as np, scipy, scipy.signal as S, inspect, textwrap, subprocess, sys, os
print("scipy", scipy.__version__)
for pz, fc in [(False,0.5),("highpass",0.5),(True,[0.3,0.6]),("bandstop",[0.3,0.6]),(True,0.5),(False,[0.3,0.6])]:
    try: S.firwin_2d((21,21),"hamming",circular=True,fc=fc,pass_zero=pz); print("before",pz,fc,"ok")
    except Exception as e: print("before",pz,fc,"ERR",e)
d=os.path.dirname(S.__file__)
print(subprocess.run(["patch","-p3","-d",d,"-i",os.path.abspath("fw.patch")],capture_output=True,text=True))
r=subprocess.run([sys.executable,"-c","""
import numpy as np, scipy.signal as S
from scipy.signal import firwin
for pz, fc in [(False,0.5),("highpass",0.5),(True,[0.3,0.6]),("bandstop",[0.3,0.6]),(True,0.5),(False,[0.3,0.6])]:
    t=S.firwin_2d((21,21),"hamming",circular=True,fc=fc,pass_zero=pz)
    print("after",pz,fc,t.shape, np.allclose(t,t[::-1,::-1]))
"""],capture_output=True,text=True); print(r.stdout,r.stderr[-1500:])
