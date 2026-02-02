
import numpy as np, pandas as pd

def generate(n=1500, seed=42):
    np.random.seed(seed)
    t = np.arange(n)
    f1 = np.sin(2*np.pi*t/24)
    f2 = np.sin(2*np.pi*t/168)
    f3 = np.cos(2*np.pi*t/365)
    f4 = np.random.normal(0,0.3,n)
    f5 = np.linspace(0,1,n)
    y = 10 + 3*f1 + 2*f2 + 1.5*f3 + 0.5*f5 + f4
    return pd.DataFrame({"f1":f1,"f2":f2,"f3":f3,"f4":f4,"f5":f5,"y":y})

if __name__=='__main__':
    generate().to_csv("data.csv", index=False)
