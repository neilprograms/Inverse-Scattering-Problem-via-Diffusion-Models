function [scatter1_real, scatter1_imag, scatter2_real, scatter2_imag, scatter3_real, scatter3_imag] = forward_operator(eta)

    N = 80;
    Ntheta = N;
    freq_1 = 2.5;
    freq_2 = 5.0;
    freq_3 = 10.0;

    %% setup the model and the domain

    h = 1/(N-1);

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

    %% process the single input
    % reshape eta to a column vector if needed
    if numel(eta) == nxi*nyi
        eta = eta(:);
    else
        error('eta must be 80x80 or 6400x1');
    end

    % background model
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

    % adding noise (optional)
    % scatter = scatter.*(1 + randn(nxi,nyi));

    % extract real and imaginary components as column vectors
    scatter1_real = real(reshape(scatter1, Ntheta^2, 1));
    scatter1_imag = imag(reshape(scatter1, Ntheta^2, 1));
    scatter2_real = real(reshape(scatter2, Ntheta^2, 1));
    scatter2_imag = imag(reshape(scatter2, Ntheta^2, 1));
    scatter3_real = real(reshape(scatter3, Ntheta^2, 1));
    scatter3_imag = imag(reshape(scatter3, Ntheta^2, 1));

end
