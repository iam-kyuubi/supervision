import io, contextlib, scipy
from scipy import optimize
from scipy.optimize import rosen
print("scipy", scipy.__version__)
for m in ['L-BFGS-B','SLSQP','TNC']:
    xs=[]
    def cb(intermediate_result): xs.append(intermediate_result.x)
    f=io.StringIO()
    with contextlib.redirect_stdout(f):
        r=optimize.minimize(rosen,[1.0,0.5],method=m,bounds=[(1,1),(0,2)],callback=cb)
    print(m, r.success, len(xs), set(len(x) for x in xs), repr(f.getvalue()[:60]))
