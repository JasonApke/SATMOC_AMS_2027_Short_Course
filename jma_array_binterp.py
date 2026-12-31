#this function contains a few bilinear interpolation subroutines
import numpy as np

def jma_array_binterp3d(arr,x,y,p,dotwod=0):
    x1 = x.astype(int)
    y1 = y.astype(int)
    x2 = x1+1
    y2 = y1+1
    np,nx,ny = arr.shape
    cond1 = (x1 >= nx-1)
    cond2 = (y1 >= ny-1)
    cond3 = (x1 < 0)
    cond4 = (y1 < 0)
    x1[cond1] = nx-2 # reflecting BCs
    x1[cond3] = 0 # 0-x1[cond1]
    x[cond1] = nx-2
    x[cond3] = 0
    x2 = x1+1
    y1[cond2] = ny-2
    y1[cond4] = 0
    y[cond2] = ny-2
    y[cond4] = 0
    y2 = y1+1

    f1 = ((x2-x)/(x2-x1))*arr[p,x1,y1]+((x-x1)/(x2-x1))*arr[p,x2,y1]
    f2 = ((x2-x)/(x2-x1))*arr[p,x1,y2]+((x-x1)/(x2-x1))*arr[p,x2,y2]

    f3 = ((y2-y)/(y2-y1))*f1+((y-y1)/(y2-y1))*f2

    return f3
def jma_array_binterp2d(arr,x,y,dotwod=0,maskneg=0,mask_oob=False):
    x1 = x.astype(int)
    y1 = y.astype(int)
    #x2 = x1+1
    #y2 = y1+1
    nxy = arr.shape
    nx = nxy[0]
    ny = nxy[1]
    #nx,ny = arr.shape
    #conditions aint cheap... lets try clip instead
    #cond1 = (x1 >= nx-1)
    #cond2 = (y1 >= ny-1)
    #cond3 = (x1 < 0)
    #cond4 = (y1 < 0)
    #x1[cond1] = nx-2 # reflecting BCs
    #x1[cond3] = 0 # 0-x1[cond1]
    ##x2 = x1+1
    #y1[cond2] = ny-2
    #y1[cond4] = 0
    #y2 = y1+1
    if(mask_oob):
        cond_oob = (x1 < 0) | (x1 > nx-2) | (y1 < 0) | (y1 > ny-2)
    x1 = np.clip(x1,0,nx-2)
    y1 = np.clip(y1,0,ny-2)
    x2 = x1+1
    y2 = y1+1


    v1 = ((x2-x)/(x2-x1))
    v2 = ((x-x1)/(x2-x1))
    if(arr.ndim > 2):
        f3 = np.copy(arr)
        nz = nxy[2]
        if(nz > 10):
            print("ERROR, you probably messed up, make sure the last dimension is less than 10", arr.shape)
            sys.exit()

        for i in range(0,nz):
            f1 = v1*arr[x1,y1,i]+v2*arr[x2,y1,i]
            f2 = v1*arr[x1,y2,i]+v2*arr[x2,y2,i]

            f3[:,:,i] = ((y2-y)/(y2-y1))*f1+((y-y1)/(y2-y1))*f2
    
    else:
        f1 = v1*arr[x1,y1]+v2*arr[x2,y1]
        f2 = v1*arr[x1,y2]+v2*arr[x2,y2]

        f3 = ((y2-y)/(y2-y1))*f1+((y-y1)/(y2-y1))*f2

    if(maskneg == 0):
        if(mask_oob):
            f3[cond_oob].mask = True
        return f3
    else:
        cond1 = ((arr[x1,y1] < 0) | (arr[x2,y1] < 0) | (arr[x1,y2] < 0) | (arr[x2,y2] < 0))
        f3[cond1] = -1 #masks the bad values w/ -1
        return f3
def jma_array_nn(arr,x,y,dotwod=0,maskneg=0):
    #print("In nearest neighbor")
    x1 = np.round(x).astype(int)
    y1 = np.round(y).astype(int)
    nxy = arr.shape
    nx = nxy[0]
    ny = nxy[1]
    #cond1 = (x1 >= nx-1)
    #cond2 = (y1 >= ny-1)
    #cond3 = (x1 < 0)
    #cond4 = (y1 < 0)
    #x1[cond1] = nx-2 # reflecting BCs
    #x1[cond3] = 0 # 0-x1[cond1]
    #y1[cond2] = ny-2
    #y1[cond4] = 0
    x1 = np.clip(x1,0,nx-2)
    y1 = np.clip(y1,0,ny-2)
    if(arr.ndim > 2):
        f3 = np.copy(arr)
        nz = nxy[2]
        if(nz > 10):
            print("ERROR, you probably messed up, make sure the last dimension is less than 10", arr.shape)
            sys.exit()

        for i in range(0,nz):
            #f1 = v1*arr[x1,y1,i]+v2*arr[x2,y1,i]
            #f2 = v1*arr[x1,y2,i]+v2*arr[x2,y2,i]

            f3[:,:,i] = arr[x1,y1,i] #((y2-y)/(y2-y1))*f1+((y-y1)/(y2-y1))*f2
    
    else:
        #f1 = v1*arr[x1,y1]+v2*arr[x2,y1]
        #f2 = v1*arr[x1,y2]+v2*arr[x2,y2]

        f3 = arr[x1,y1] #((y2-y)/(y2-y1))*f1+((y-y1)/(y2-y1))*f2

    if(maskneg == 0):
        return f3
    else:
        cond1 = ((arr[x1,y1] < 0) | (arr[x2,y1] < 0) | (arr[x1,y2] < 0) | (arr[x2,y2] < 0))
        f3[cond1] = -1 #masks the bad values w/ -1
        return f3

def jma_array_binterp(arr,x,y,dotwod=0):
    ny2,nx2 = x.shape
    x = np.ravel(x)
    y = np.ravel(y)
    x1 = x.astype(int)
    y1 = y.astype(int)
    x2 = x1+1
    y2 = y1+1
    x1 = np.ravel(x1)
    x2 = np.ravel(x2)
    y1 = np.ravel(y1)
    y2 = np.ravel(y2)
    ny,nx = arr.shape
    cond1 = (x1 >= nx-1)
    cond2 = (y1 >= ny-1)
    cond3 = (x1 < 0)
    cond4 = (y1 < 0)
    x1[cond1] = nx-2 # reflecting BCs
    x1[cond3] = 0 # 0-x1[cond1]
    x[cond1] = nx-2
    x[cond3] = 0
    x2 = x1+1
    y1[cond2] = ny-2
    y1[cond4] = 0
    y[cond2] = ny-2
    y[cond4] = 0
    y2 = y1+1


    arr = np.ravel(arr)
    f1 = ((x2-x)/(x2-x1))*arr[x1+nx*y1]+((x-x1)/(x2-x1))*arr[x2+nx*y1]
    f2 = ((x2-x)/(x2-x1))*arr[x1+nx*y2]+((x-x1)/(x2-x1))*arr[x2+nx*y2]

    f3 = ((y2-y)/(y2-y1))*f1+((y-y1)/(y2-y1))*f2

    if dotwod == 1:
        f3 = np.reshape(f3,(ny2,nx2)) #no need for this step I don't think?
    return f3
def jma_vector_binterp(arr,x,y):
    x1 = x.astype(int)
    y1 = y.astype(int)
    x2 = x1+1
    y2 = y1+1
    x1 = np.ravel(x1)
    x2 = np.ravel(x2)
    y1 = np.ravel(y1)
    y2 = np.ravel(y2)
    ny,nx = arr.shape
    cond1 = (x1 >= nx-1)
    cond2 = (y1 >= ny-1)
    cond3 = (x1 < 0)
    cond4 = (y1 < 0)
    x1[cond1] = nx-2
    x1[cond3] = 0
    x[cond1] = nx-2
    x[cond3] = 0
    x2 = x1+1
    y1[cond2] = ny-2
    y1[cond4] = 0
    y[cond2] = ny-2
    y[cond4] = 0
    y2 = y1+1


    arr = np.ravel(arr)
    f1 = ((x2-x)/(x2-x1))*arr[x1+nx*y1]+((x-x1)/(x2-x1))*arr[x2+nx*y1]
    f2 = ((x2-x)/(x2-x1))*arr[x1+nx*y2]+((x-x1)/(x2-x1))*arr[x2+nx*y2]

    f3 = ((y2-y)/(y2-y1))*f1+((y-y1)/(y2-y1))*f2

    return f3
