import math
import matplotlib.pyplot as plt
import numpy as np

def tri_shape_func(x1,y1,x2,y2,x3,y3):
    area = ((x2*y3-x3*y2)-(x1*y3-x3*y1)+(x1*y2-x2*y1))/2
    N11 = (1/(2*area))*(x2*y3-x3*y2)
    N12 = (1/(2*area))*(y2-y3)
    N13 = (1/(2*area))*(x3-x2)

    N21 = (1/(2*area))*(x3*y1-x1*y3)
    N22 = (1/(2*area))*(y3-y1)
    N23 = (1/(2*area))*(x1-x3)

    N31 = (1/(2*area))*(x1*y2-x2*y1)
    N32 = (1/(2*area))*(y1-y2)
    N33 = (1/(2*area))*(x2-x1)

    H1x = (y2-y3)/(2*area)
    H1y = (x3-x2)/(2*area)
    H2x = (y3-y1)/(2*area)
    H2y = (x1-x3)/(2*area)
    H3x = (y1-y2)/(2*area)
    H3y = (x2-x1)/(2*area)

    N_func = np.asarray([[N11,N12,N13],[N21,N22,N23],[N31,N32,N33]])
    H = np.asarray([[H1x,0,H2x,0,H3x,0],[0,H1y,0,H2y,0,H3y],[H1y,H1x,H2y,H2x,H3y,H3x]])

    return [N_func,H]
  
def tri_elem_shape(N_mat,x,y):
    N = np.matmul(N_mat,[1,x,y])
    return np.asarray([[N[0],0,N[1],0,N[2],0],[0,N[0],0,N[1],0,N[2]]])

N_mat, H = tri_shape_func(2,0,4,2,0,3)

d = [0.05,0,0.25,0.4,-0.1,0.2]

strain = np.matmul(H,d)
print(f'Strain: {strain}')

## This part is just for plotting the triangle

def sign(x):
    return 1*(x > 0) - 1*(x < 0)

def is_point_in_triangle(A,B,C,P):
    AB = [B[0]-A[0],B[1]-A[1]]
    BC = [C[0]-B[0],C[1]-B[1]]
    CA = [A[0]-C[0],A[1]-C[1]]
    AP = [P[0]-A[0],P[1]-A[1]]
    BP = [P[0]-B[0],P[1]-B[1]]
    CP = [P[0]-C[0],P[1]-C[1]]
    dir1 = np.cross(AB,AP)
    dir2 = np.cross(BC,BP)
    dir3 = np.cross(CA,CP)
    return sign(dir1) == sign(dir2) and sign(dir2) == sign(dir3)

X_res = 500
Y_res = 500
X_start = 0
X_stop = 4
Y_start = 0
Y_stop = 3

x_vals = np.linspace(X_start,X_stop,X_res,True,dtype='d')
y_vals = np.linspace(Y_start,Y_stop,Y_res,True,dtype='d')

map = np.zeros((X_res,Y_res),dtype='d')
deformed_map = np.zeros((X_res,Y_res),dtype='d')


A = [2,0]
B = [4,2]
C = [0,3]

scale_deform = 1


for i in range(X_res):
    for j in range(Y_res):
        is_valid = is_point_in_triangle(A,B,C,[x_vals[i],y_vals[j]])
        displacement = np.matmul(tri_elem_shape(N_mat,x_vals[i],y_vals[j]),d)
        deformed_map[j,i] = is_point_in_triangle(A,B,C,[x_vals[i]-displacement[0]*scale_deform,y_vals[j]-displacement[1]*scale_deform])
        map[j,i] = is_valid*np.linalg.norm(displacement)
    # print(f'{100*i/X_res}% Complete')

# print(np.matmul(tri_elem_shape(N_mat,2,0),d))
# print(np.matmul(tri_elem_shape(N_mat,4,2),d))
# print(np.matmul(tri_elem_shape(N_mat,0,3),d))

plt.figure()
X, Y = np.meshgrid(x_vals,y_vals)
plt.contour(X,Y,map,10,colors=['black'])
plot = plt.pcolormesh(X,Y,map)
plt.xlabel("x-coord")
plt.ylabel("y-coord")
plt.title("Plot of deformation on a triangular element")
plt.colorbar(label="Absolute deformation")

plt.figure()
plot = plt.pcolormesh(X,Y,deformed_map)
plt.show()