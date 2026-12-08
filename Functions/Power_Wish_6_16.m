
% 2-D Manifold Study with variate sample size.
% X from Wishart, Y from lognormal.
% Euclidean Distance.
% Using parametric bootstrap for estimation

clear
tic

% Parameters
sigma = [3 6; 6 15];  % Covariance matrix
df = 3;               % Degrees of freedom for Wishart
lambda = 0.7;         % Split ratio
B = 1000;             % Number of test iterations
A = 1000;             % Number of bootstrap samples
k = 3;                % k for k-NN test
alpha = 0.05;         % Significance level

% Sample sizes to test
N_values = 200:50:500;  % Renamed from 'n' to avoid confusion

% Preallocate results
powerK = zeros(1, length(N_values));
powerE = zeros(1, length(N_values));

% Start parallel pool
if isempty(gcp('nocreate'))
    parpool;
end

parfor mind = 1:length(N_values)
    current_N = N_values(mind);
    current_n = round(current_N * lambda);
    m = current_N - current_n;
    
    % Preallocate arrays
    x = zeros(2, 2, current_N);
    U = zeros(2, 2, current_N);
    V = zeros(current_N, 3);
    Xv = zeros(current_N, 3);
    
    % Generate data
    for ind = 1:current_N
        x(:, :, ind) = wishrnd(sigma, df);
        U(:, :, ind) = logm(x(:, :, ind));
        V(ind, :) = vecd2(U(:, :, ind));
        Xv(ind, :) = vecd2(x(:, :, ind));
    end
    
    % Split data
    Xv2 = Xv(current_n+1:current_N, :);
    V1 = V(1:current_n, :);
    V2 = V(current_n+1:current_N, :);
    
    % Bootstrap
    a = mean(V1);
    b = cov1para(V1);
    ahat = cell(A, 1);
    bhat = cell(A, 1);
    
    for i = 1:A
        Boot = mvnrnd(a, b, m);
        ahat{i} = mean(Boot);
        bhat{i} = cov1para(Boot);
    end
    
    % Estimation
    amat = cell2mat(ahat);
    muhat = mean(amat);
    
    % Calculate sighat
    sighat = zeros(3, 3);
    for l = 1:A
        sighat = sighat + bhat{l};
    end
    sighat = sighat / A;
    
    % Testing
    RejectK = zeros(1, B);
    RejectE = zeros(1, B);
    Rv = zeros(m, 3);  % Preallocate
    
    for pind = 1:B
        S = mvnrnd(muhat, sighat, m);
        R = dataexp(S);
        
        for ind = 1:m
            Rv(ind, :) = vecd2(R(:, :, ind));
        end
        
        RejectK(pind) = KNNTEST(Xv2, Rv, alpha, k);
        RejectE(pind) = etest_new(Xv2, Rv, A, alpha);
    end
    
    powerK(mind) = mean(RejectK);
    powerE(mind) = mean(RejectE);
end

toc

% Display results
disp('KNN Power:');
disp(powerK);
disp('Energy Test Power:');
disp(powerE);

% Plot results
figure
plot(N_values, powerK, 'r-o', 'LineWidth', 2)
hold on
plot(N_values, powerE, 'b-s', 'LineWidth', 2)
hold off
xlabel('Sample Size (N)')
ylabel('Power')
legend('KNN', 'Energy', 'Location', 'best')
title('Power Comparison of Tests')
grid on


powerK = [0.1090    0.1770    0.2420   0.3800  0.4040   0.7970  0.8110 ];


powerE = [0.0620    0.0690    0.0630    0.3120    0.4200    0.4260    0.7650];



figure
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 8 6]); % 设置图形大小（宽6英寸，高4英寸）
hold on
plot(N_values,powerE,"green", 'LineWidth', 2)
plot(N_values,powerK,"blue", 'LineWidth', 2)

hold off
xlabel('sample size','FontSize', 16)
ylabel('power','FontSize', 16)
title("Alternative Case",'FontSize', 16)
legend("Engergy",'KNN','significance level','FontSize', 16)

% Save results
save Power_Wish_6_16_3.mat 


