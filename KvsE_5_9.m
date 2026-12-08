%H_A， MVT vs  MVN
clear ;
tic

% Parameters
N = 200;      % Sample sizes
lambda = 0.7;       % Split ratio
n = lambda.*N;      % Size of x1
alpha = 0.05;       % Significance level
k = 5;              % KNN parameter
A = 5000;            % Bootstrap iterations
B = 5000;           % Test iterations
d = [2 4 6 8 10 20];              % Dimension
df = 2;             % Degrees of freedom for t-distribution

% Preallocate results
powerE = zeros(1, length(N));
powerK = zeros(1, length(N));

%rng(42); % Set random seed for reproducibility

for dind = 1:length(d)
    current_N = N;
    current_n = n;

    % ==============================================
    % Step 1: Generate x from multivariate t-distribution
    % ==============================================
    mu_x = zeros(1, d(dind));
    sigma_x = eye(d(dind)); % Initial covariance

    % Generate x ~ MVT(df=2)
    x = mvtrnd(sigma_x, df, current_N);

    % Split into x1 (for bounds) and x2 (for testing)
    x1 = x(1:current_n, :);
    x2 = x(current_n+1:end, :);

    % ==============================================
    % Step 2: Bootstrap to estimate bounds [aA, bA]
    % ==============================================
    mu_hat = mean(x1);
    sigma_hat = cov1para(x1);

    % Bootstrap to estimate parameter variability
    mu_boot = zeros(A, d(dind));
    sigma_boot = zeros(d(dind), d(dind), A);

    for i = 1:A
        Boot = mvnrnd(mu_hat, sigma_hat, current_n);
        mu_boot(i,:) = mean(Boot,1);
        sigma_boot(:,:,i) = cov1para(Boot);
    end

    % Get final parameter estimates (mean across bootstraps)
    mu_final = mean(mu_boot, 1);
    log_b = zeros(size(sigma_boot));
    for i = 1:A
        log_b(:,:,i) = logm(sigma_boot(:,:,i));  % 矩阵对数
    end
    sigma_final = expm(mean(log_b, 3));          % 矩阵指

    % ==============================================
    % Step 3: Generate y from multivariate normal
    % ==============================================
    rejectK = zeros(1, B);
    rejectE = zeros(1, B);

    parfor pind = 1:B

        % Generate y from MVN with Ledoit-Wolf shrinkage
        y = mvnrnd(mu_final, sigma_final, current_n);
        %y = mvnrnd(mean(y), cov1para(y), current_n); % Stabilize covariance

        % Standardize scales between x2 and y
        x2_scaled = zscore(x2);
        y_scaled = zscore(y);

        % Perform tests
        [rejectK(pind), ~] = KNNTEST(x2_scaled, y_scaled, alpha, k);
        rejectE(pind) = etest_new(x2_scaled, y_scaled, A, alpha);
    end

    powerE(dind) = mean(rejectE);
    powerK(dind) = mean(rejectK);

    fprintf('N = %3d: PowerE = %.3f, PowerK = %.3f\n', ...
        current_N, powerE(dind), powerK(dind));
end

toc

% Plot results
figure;
plot(d, powerE, 'ro-', 'LineWidth', 2, 'DisplayName', 'Energy Test');
hold on;
plot(d, powerK, 'bs--', 'LineWidth', 2, 'DisplayName', 'KNN Test');
yline(alpha, 'k--', 'DisplayName', 'Alpha level');
xlabel('Sample Size N');
ylabel('Power');
title('lambda=0.7');
legend('Location', 'best');
grid on;

save KvsE_5_9_2.mat
%% H_0
clear ;
tic

% Parameters
N = 200;      % Sample sizes
lambda = 0.7;       % Split ratio
n = lambda.*N;      % Size of x1
alpha = 0.05;       % Significance level
k = 5;              % KNN parameter
A = 1000;            % Bootstrap iterations
B = 1000;           % Test iterations
d = [2 4 6 8 10 20];              % Dimension
df = 2;             % Degrees of freedom for t-distribution

% Preallocate results
powerE = zeros(1, length(N));
powerK = zeros(1, length(N));

%rng(42); % Set random seed for reproducibility

for dind = 1:length(d)
    current_N = N;
    current_n = n;

    % ==============================================
    % Step 1: Generate x from multivariate t-distribution
    % ==============================================
    mu_x = zeros(1, d(dind));
    sigma_x = eye(d(dind)); % Initial covariance

    % Generate x ~ MVT(df=2)
    x = mvnrnd(mu_x,sigma_x, current_N);

    % Split into x1 (for bounds) and x2 (for testing)
    x1 = x(1:current_n, :);
    x2 = x(current_n+1:end, :);

    % ==============================================
    % Step 2: Bootstrap to estimate bounds [aA, bA]
    % ==============================================
    mu_hat = mean(x1);
    sigma_hat = cov1para(x1);

    % Bootstrap to estimate parameter variability
    mu_boot = zeros(A, d(dind));
    sigma_boot = zeros(d(dind), d(dind), A);

    for i = 1:A
        Boot = mvnrnd(mu_hat, sigma_hat, current_n);
        mu_boot(i,:) = mean(Boot,1);
        sigma_boot(:,:,i) = cov1para(Boot);
    end

    % Get final parameter estimates (mean across bootstraps)
    mu_final = mean(mu_boot, 1);

    log_b = zeros(size(sigma_boot));
    for i = 1:A
        log_b(:,:,i) = logm(sigma_boot(:,:,i));  % 矩阵对数
    end
    sigma_final = expm(mean(log_b, 3));          % 矩阵指

    % ==============================================
    % Step 3: Generate y from multivariate normal
    % ==============================================
    rejectK = zeros(1, B);
    rejectE = zeros(1, B);

    parfor pind = 1:B

        % Generate y from MVN with Ledoit-Wolf shrinkage
        y = mvnrnd(mu_final, sigma_final, current_n);
        %y = mvnrnd(mean(y), cov1para(y), current_n); % Stabilize covariance

        % Standardize scales between x2 and y
        x2_scaled = zscore(x2);
        y_scaled = zscore(y);

        % Perform tests
        [rejectK(pind), ~] = KNNTEST(x2_scaled, y_scaled, alpha, k);
        rejectE(pind) = etest_new(x2_scaled, y_scaled, A, alpha);
    end

    powerE(dind) = mean(rejectE);
    powerK(dind) = mean(rejectK);

    % fprintf('N = %3d: PowerE = %.3f, PowerK = %.3f\n', ...
    %     current_N, powerE(dind), powerK(dind));
end

toc

% Plot results
figure;
plot(d, powerE, 'ro-', 'LineWidth', 2, 'DisplayName', 'Energy Test');
hold on;
plot(d, powerK, 'bs--', 'LineWidth', 2, 'DisplayName', 'KNN Test');
yline(alpha, 'k--', 'DisplayName', 'Alpha level');
xlabel('Sample Size N');
ylabel('Power');
title('lambda=0.9');
legend('Location', 'best');
grid on;

save KvsE_5_9_H0.mat