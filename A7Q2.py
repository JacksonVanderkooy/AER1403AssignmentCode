import math
import matplotlib.pyplot as plt
import numpy as np

def rect_shape_funcs(x1,x2,y1,y3,x,y):
    A = (x1-x2)*(y1-y3)
    N1 = ((x-x2)*(y-y3))/A
    N2 = -((x-x1)*(y-y3))/A
    N3 = ((x-x1)*(y-y1))/A
    N4 = -((x-x2)*(y-y1))/A
    N = np.asarray([[N1,0,N2,0,N3,0,N4,0],
                    [0,N1,0,N2,0,N3,0,N4]])

    H1x = (y-y3)/A
    H1y = (x-x2)/A
    H2x = -(y-y3)/A
    H2y = -(x-x1)/A
    H3x = (y-y1)/A
    H3y = (x-x1)/A
    H4x = -(y-y1)/A
    H4y = -(x-x2)/A
    H = np.asarray([[H1x,0,H2x,0,H3x,0,H4x,0],
                    [0,H1y,0,H2y,0,H3y,0,H4y],
                    [H1y,H1x,H2y,H2x,H3y,H3x,H4y,H4x]])
    return N, H

Nodes = [[0,0],
         [2,0],
         [2,1],
         [0,1]]

Displacements = [[0.01,0.05],
                 [-0.04,-0.02],
                 [0.03,-0.03],
                 [-0.02,0.03]]

d = np.reshape(Displacements,-1)

E = 110000000 # Youngs
v = 0.3 # Poisson
D = (E/(1-(v*v)))*np.asarray([[1,v,0],
                              [v,1,0],
                              [0,0,(1-v)/2]])

X_res = 100
Y_res = 100
X_start = 0
X_stop = 2
Y_start = 0
Y_stop = 1

x_vals = np.linspace(X_start,X_stop,X_res,True,dtype='d')
y_vals = np.linspace(Y_start,Y_stop,Y_res,True,dtype='d')

d_map = np.zeros((X_res,Y_res),dtype='d')
s1_map = np.zeros((X_res,Y_res),dtype='d')
s2_map = np.zeros((X_res,Y_res),dtype='d')
s3_map = np.zeros((X_res,Y_res),dtype='d')

for i in range(X_res):
    for j in range(Y_res):
        N, H = rect_shape_funcs(Nodes[0][0],Nodes[1][0],Nodes[0][1],Nodes[2][1],x_vals[i],y_vals[j])
        displacement = np.matmul(N,d)
        strain = np.matmul(H,d)
        stress = np.matmul(D,strain)
        d_map[j,i] = np.linalg.norm(displacement)
        s1_map[j,i] = stress[0]
        s2_map[j,i] = stress[1]
        s3_map[j,i] = stress[2]
        

plt.figure()
X, Y = np.meshgrid(x_vals,y_vals)
plt.contour(X,Y,d_map,10,colors=['black'])
plot = plt.pcolormesh(X,Y,d_map)
plt.xlabel("x-coord")
plt.ylabel("y-coord")
plt.title("Plot of total deformation on a rectangular element")
plt.colorbar(label="Absolute deformation")

plt.figure()
plt.contour(X,Y,s1_map,10,colors=['black'])
plt.colorbar(label="Stress-x")
plt.contour(X,Y,s2_map,10,colors=['blue'])
plt.colorbar(label="Stress-y")
plt.contour(X,Y,s3_map,10,colors=['red'])
plt.colorbar(label="Stress-Shear")
plt.xlabel("x-coord")
plt.ylabel("y-coord")
plt.title("Contours of stress on a rectangular element")

plt.show()