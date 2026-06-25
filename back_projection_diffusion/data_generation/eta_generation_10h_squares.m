%% setup scaling parameters
clear
addpath('src')

% Resolution of the perturbation n_{\eta}
N = 80;

% Number of the perturbations
n = 500;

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

% Xi will give you columns of the x-coordinates:
% 1 2 3 ... 80
% 1 2 3 ... 80
% ...
% 1 2 3 ... 80

% Yi will give you rows of the y-coordinates:
% 1 1 1 ... 1
% 2 2 2 ... 2
% ...
% 80 80 80 ... 80

% size of the simulation domain
npml = 20;
nx = nxi + 2*npml;
ny = nyi + 2*npml;

x  = [xi(1)+(-npml:-1)*h xi xi(end)+(1:npml)*h];
y  = [yi(1)+(-npml:-1)*h yi yi(end)+(1:npml)*h];

[X,Y] = meshgrid(x,y);

%%
ns_max = 20; % max number of squares
ns = 20;    % actual number of squares
scatter_width_per_mesh = 10;    % width of each square in terms of number of mesh points
delta_m = 0.2; % magnitude of the perturbation


etas = zeros(N^2, n); % reshapes the meshgrid into a column vector of size N^2 x 1

%% 
for i = 1:n
    % generates ns_max random points in a circle of radius 0.35
    % For a uniform area distribution, consider a circle of radius 1.
    % The CDF (cumulative) distribution function pi * r^2 / pi * 1^2 = r^2

    % So sampling from a r ~ U(0, 1) and taking the square root...
    % P(sqrt(U) ≤ R) = P(U ≤ R^2) = R^2 which is the correct CDF!
    r_tmp = 0.35*sqrt(rand(ns_max, 1));
    % Generates ns_max random angles (unifornmly distributed)
    theta_tmp = 2*pi*rand(ns_max, 1);
    % Converts to cartesian coordinates
    centres = diag(r_tmp)*[cos(theta_tmp), sin(theta_tmp)];
    for ii = 1:ns
        Xi_tmp = Xi(:)-centres(ii,1); % shifts the x-coordinates of the meshgrid to be centered at the random point
        Yi_tmp = Yi(:)-centres(ii,2); % shifts the y-coordinates of the meshgrid to be centered at the random point
        eta_new = abs(Xi_tmp)<=0.5*scatter_width_per_mesh*h;
        eta_new = eta_new.*(abs(Yi_tmp)<=0.5*scatter_width_per_mesh*h);
        % creates a mask of a 1's as a square of side length scatter_width_per_mesh*h centered at the random point
        % and 0's elsewhere
        eta_new = delta_m*eta_new; % scales the square to have magnitude delta_m
    

        % update for each square
        if ii == 1
            eta = eta_new;
        else
            eta = eta + eta_new;
        end
    end 
    % reshapes eta back into a column vector of size N^2 x 1
    % saves this as the i-th perturbation
    % 
    % etas(:,i) is the i-th perturbation (with ns squares)
    % etas holds n = 500 perturbations
    etas(:,i) = reshape(eta, N^2, 1);
end

%%
figure
DisplayField(etas(:,6),xi,yi,0)

%%
h5create('eta.h5','/eta',[N^2, n]);
h5write('eta.h5','/eta', etas);
