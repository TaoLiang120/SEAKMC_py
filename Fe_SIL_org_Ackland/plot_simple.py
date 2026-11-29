import sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation

#,isp,barrier,prefactor,ebias,
#dtot,dmag,dmax,dsum,adsum,dmagx,dmagy,dmagz,
#dmaxx,dmaxy,dmaxz,vmaxx,vmaxy,vmaxz,dsumx,dsumy,dsumz,adsumx,adsumy,adsumz,
#dtotfs,dmagfs,dmaxfs,dsumfs,adsumfs
#dmagxfs,dmagyfs,dmagzfs,dmaxxfs,dmaxyfs,dmaxzfs,vmaxxfs,vmaxyfs,vmaxzfs,dsumxfs,dsumyfs,dsumzfs,adsumxfs,adsumyfs,adsumzfs,
#dtotfi,dmagfi,dmaxfi,dsumfi,adsumfi
#dmagxfi,dmagyfi,dmagzfi,dmaxxfi,dmaxyfi,dmaxzfi,vmaxxfi,vmaxyfi,vmaxzfi,dsumxfi,dsumyfi,dsumzfi,adsumxfi,adsumyfi,adsumzfi

plot_prop ="NSteps"
yplot_prop = ["barrier", "dmaxfi"]
nplot = len(yplot_prop)
ythres = 0.7
colors=["b","g","r","g","c","k"]
def plot_results(filename):
    This_Path = os.getcwd()
    nsubplot = 1 #len(yplot_prop)
    nline = len(yplot_prop)

    #fig = plt.figure()
    ##fig.suptitle("VN disp", fontsize=16)
    lines = [None]*nline
    axs = [None]*nsubplot
    for iplot in range(nsubplot):
        #axs[iplot] = plt.subplot(nsubplot, 1, iplot+1)
        fsummary = os.path.join(This_Path, filename)
        df = pd.read_csv(fsummary)
        x = df["idsps"].to_numpy()
        yy=df["dmaxfi"].to_numpy()
        vx = np.compress(yy>ythres, x, axis=0)
        print(vx)
        print("===")
        for iline in range(nline):
            thiscol = yplot_prop[iline]
            y = df[thiscol].to_numpy()
            #lines[iline], = axs[iplot].plot(x, y, color=colors[iline], linewidth=1.5)
            vy = np.compress(yy>ythres, y, axis=0)
            print(vy)
            print("===")
            
        #if iplot==0: plt.legend(lines, yplot_prop, loc= 'upper right', fontsize=14)
        #else: plt.legend(lines, yplot_prop, loc= 'upper left', fontsize=14)
        #plt.setp(axs[iplot].get_yticklabels(), fontsize=14)
        #plt.setp(axs[iplot].get_xticklabels(), fontsize=14, visible=True)
    #plt.show()


This_Path = os.getcwd()

plot_results("SPOut/KMC_0_SPs.csv")

