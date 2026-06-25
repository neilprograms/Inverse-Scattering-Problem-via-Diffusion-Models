% Script: compare_eta_eta_pred_with_error.m
clear; clc;

%% Parameters
file_name = 'results_b_equinet_cnn_squares.h5';
i = 10;         % index (1 to 500)
npml = 0;       % PML border

%% Generate xi, yi
N = 80;
h = 1 / (N - 1);
c = ones(N, N);
nxi  = size(c, 2);
nyi  = size(c, 1);
xi = h * (0:nxi-1) - 0.5;
yi = h * (0:nyi-1) - 0.5;

%% Read datasets
eta      = h5read(file_name, '/eta');      % [1,80,80,500]
eta_pred = h5read(file_name, '/eta_pred'); % [1,80,80,10,500]

% Remove singleton first dimension
eta = squeeze(eta);        % [80,80,500]
eta_pred = squeeze(eta_pred); % [80,80,10,500]

% Pick first batch entry if batch dimension exists
if ndims(eta_pred) == 4
    eta_pred = squeeze(eta_pred(:,:,1,:)); % [80,80,500]
end

%% Check index
if i < 1 || i > size(eta,3)
    error('Index i is out of range. Must be between 1 and %d.', size(eta,3));
end

%% Extract ith image as vector
u_eta_vec      = reshape(eta(:,:,i), [], 1);
u_eta_pred_vec = reshape(eta_pred(:,:,i), [], 1);

%% Compute error
diff = u_eta_vec - u_eta_pred_vec;
l2_error = norm(diff);                % L2 norm
mae = mean(abs(diff));                % mean absolute error

fprintf('Image %d error metrics:\n', i);
fprintf('  L2 norm of difference: %.6f\n', l2_error);
fprintf('  Mean absolute error:   %.6f\n', mae);

%% Display side-by-side
figure('Name', sprintf('Comparison of eta and eta_pred, image %d', i), 'NumberTitle', 'off');

% Display eta
subplot(1,2,1);
DisplayField(u_eta_vec, xi, yi, npml);
title(sprintf('eta (image %d)', i));
colorbar;

% Display eta_pred
subplot(1,2,2);
DisplayField(u_eta_pred_vec, xi, yi, npml);
title(sprintf('eta pred (image %d)', i));
colorbar;
