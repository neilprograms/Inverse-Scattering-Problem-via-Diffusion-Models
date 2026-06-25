%% setup parameters
clear
addpath('src')

% Resolution of the perturbation n_{\eta}
N = 80;

% Dimension of the scattering data
Ntheta = N;

% Size of the scattering data
n = 500;

% Three frequencies of the data. Each frequency is the frequency of the impinging waves that will be scattered 
% by the perturbation 
freq_1 = 2.5;
freq_2 = 5.0;
freq_3 = 10.0;

% Directory to load the perturbation
dir_load = 'eta.h5';

% Directory to save the scattering data
dir_save = 'scatter.h5';

%% setup the model and the domain

h =  1/(N-1);

% background wavespeed
c = ones(N,N);
 
% size of the model in interior domain
nxi  = size(c,2);
nyi  = size(c,1);
ni   = nxi*nyi;

xi = h*(0:nxi-1) - 0.5;
yi = h*(0:nyi-1) - 0.5;

[Xi,Yi] = meshgrid(xi,yi);

% size of the simulation domain
npml = 20;
nx = nxi + 2*npml;
ny = nyi + 2*npml;

x  = [xi(1)+(-npml:-1)*h xi xi(end)+(1:npml)*h];
y  = [yi(1)+(-npml:-1)*h yi yi(end)+(1:npml)*h];

% a meshgrid with an inside of [-0.5,0.5]x[-0.5,0.5] with grid size split into 80
% and a pml layer of 20 grid points on each side
[X,Y] = meshgrid(x,y);

% order of accuracy
order = 8;

% intensity of the pml absorbtion
sigmaMax = 80;
%%
etas = h5read(dir_load,'/eta');

%%
% the number of angles of the sources and detectors (they are set to be the same).
dtheta = 2*pi/(Ntheta);

theta = linspace(pi, 3*pi-dtheta, Ntheta);
% sweeps a full circle from left to right
d = [cos(theta).' sin(theta).'];
% converts the angles to direction vectors (Ntheta x 2)
theta_r = dtheta*(0:Ntheta-1);
% angles from 0 to 2pi
r = [cos(theta_r).' sin(theta_r).'];
% convers the angles to direction vectors (Ntheta x 2)

points_query = 0.5*r; % scales each vector by 0.5 to be on the circle of radius 0.5
project_mat = zeros(Ntheta, nx, ny); 

% 3D matrix of size Ntheta x nx x ny

for ii = 1:nx
    for jj = 1:ny
        % iterates through all grid points (including pml)
        mat_dummy = zeros(nx,ny);
        mat_dummy(ii,jj) = 1;
        % x and y are the grid points which are both row vectors of size nx + 2 * pml
        project_mat(:,ii,jj) = interp2(x,y,... 
                                   reshape(mat_dummy, nx, ny),...
                                   points_query(:,1),... % x-coordinates of the scaled direction vectors 
                                   points_query(:,2));   % y-coordinates of the scaled direction vectors

        % result is a vector of length Ntheta of interpolated values which is stored for each grid point (ii, jj)
        % essentially a weighting of how much each grid point contributes to each detector (calculated linearly)
    end
end

% properly reshaping and making it sparse
% maps from a direction vector to (ii, jj) via (jj-1)*nx + ii indexing
project_mat = sparse(reshape(project_mat, Ntheta, nx*ny));

% creates a empty matrix of size Ntheta^2 to store n perturbations
scatter_real_freq_1 = zeros(Ntheta^2, n);
scatter_imag_freq_1 = zeros(Ntheta^2, n);
scatter_real_freq_2 = zeros(Ntheta^2, n);
scatter_imag_freq_2 = zeros(Ntheta^2, n);
scatter_real_freq_3 = zeros(Ntheta^2, n);
scatter_imag_freq_3 = zeros(Ntheta^2, n);
%%
omega1 = freq_1*2*pi;
omega2 = freq_2*2*pi;
omega3 = freq_3*2*pi;
U_in1 = exp(1i*omega1*(X(:)*d(:,1).'+ Y(:)*d(:,2).'));
U_in2 = exp(1i*omega2*(X(:)*d(:,1).'+ Y(:)*d(:,2).'));
U_in3 = exp(1i*omega3*(X(:)*d(:,1).'+ Y(:)*d(:,2).'));
% X(:) is a column vector of size (nx*ny)
% d(:,1) is a row vector of size Ntheta
% result: matrices of size (nx*ny) x Ntheta where each column is the incident wave for a direction
% calculates the impinging wave at each grid point for each direction
%%   
for i = 1:n
    i
    eta = etas(:,i);
    % iterating through each perturbation
    m = 1 + eta;  
    eta_ext = ExtendModel(eta,nxi,nyi,npml);
    mext = ExtendModel(m,nxi,nyi,npml);
    
    % final Helmholtz operator for each frequency
    H1 = HelmholtzMatrix(mext,nx,ny,npml,h,...
        sigmaMax,order,omega1,'compact_explicit');
    H2 = HelmholtzMatrix(mext,nx,ny,npml,h,...
        sigmaMax,order,omega2,'compact_explicit');
    H3 = HelmholtzMatrix(mext,nx,ny,npml,h,...
        sigmaMax,order,omega3,'compact_explicit');
    
    
    % building the right hand sides
    S1 = bsxfun(@times, -omega1^2*eta_ext, U_in1);
    S2 = bsxfun(@times, -omega2^2*eta_ext, U_in2);
    S3 = bsxfun(@times, -omega3^2*eta_ext, U_in3);
    
    % solving the equation
    U1 = H1\S1;
    U2 = H2\S2;
    U3 = H3\S3;
    
    % this is our "real data"
    scatter1 = project_mat*U1;
    scatter2 = project_mat*U2;
    scatter3 = project_mat*U3;
    
%     % adding noise
%     scatter = scatter.*(1 + randn(nxi,nyi));
    scatter_real_freq_1(:,i) = real(reshape(scatter1, Ntheta^2, 1));
    scatter_imag_freq_1(:,i) = imag(reshape(scatter1, Ntheta^2, 1));
    scatter_real_freq_2(:,i) = real(reshape(scatter2, Ntheta^2, 1));
    scatter_imag_freq_2(:,i) = imag(reshape(scatter2, Ntheta^2, 1));
    scatter_real_freq_3(:,i) = real(reshape(scatter3, Ntheta^2, 1));
    scatter_imag_freq_3(:,i) = imag(reshape(scatter3, Ntheta^2, 1));
end

%%
figure
DisplayField(scatter_imag_freq_2(:,8),xi,yi,0)

%%
h5create(dir_save,'/scatter_imag_freq_1',[Ntheta^2, n]);
h5create(dir_save,'/scatter_real_freq_1',[Ntheta^2, n]);
h5create(dir_save,'/scatter_imag_freq_2',[Ntheta^2, n]);
h5create(dir_save,'/scatter_real_freq_2',[Ntheta^2, n]);
h5create(dir_save,'/scatter_imag_freq_3',[Ntheta^2, n]);
h5create(dir_save,'/scatter_real_freq_3',[Ntheta^2, n]);

%%
h5write(dir_save, '/scatter_real_freq_1', scatter_real_freq_1);
h5write(dir_save, '/scatter_imag_freq_1', scatter_imag_freq_1);
h5write(dir_save, '/scatter_real_freq_2', scatter_real_freq_2);
h5write(dir_save, '/scatter_imag_freq_2', scatter_imag_freq_2);
h5write(dir_save, '/scatter_real_freq_3', scatter_real_freq_3);
h5write(dir_save, '/scatter_imag_freq_3', scatter_imag_freq_3);

