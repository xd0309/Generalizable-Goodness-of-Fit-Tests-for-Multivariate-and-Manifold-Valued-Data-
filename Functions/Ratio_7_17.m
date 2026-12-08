
% Bivariate: X from Uniform, Y from MVN, under HA (Optimized with lambda = 1-r)
%Variate sample size, fixed dimension
clear
tic

alpha = 0.05;
N = 1000;
lambda = 0.1:0.1:0.9;  % lambda = 1 - r
m = round((1 - lambda) * N);  % m = round(r*N)
n = N - m;             % n = round(lambda*N)
B = 1000;
A = 1000;
k = 3;
P = 2;

% Preallocate results
power = zeros(length(lambda), length(P));
Reject_all = cell(B, 1);  % Store results from each B iteration

% Outer parfor loop for parallel processing
parfor qind = 1:B
    Reject = zeros(length(lambda), length(P));  % Store results per lambda and P
    
    for pind = 1:length(lambda)
        for mind = 1:length(P)
            % Generate uniform data X
            x = unifrnd(0, 1, N, P(mind));
            x1 = x(1:n(pind), :);
            x2 = x((n(pind)+1):N, :);
            
            % Bootstrap estimation for MVN parameters
            Ba = mean(x1);
            Bb = cov(x1, 1);
            
            % Vectorized bootstrap (avoid cell arrays)
            a_temp = zeros(A, P(mind));
            b_temp = zeros(P(mind), P(mind), A);
            
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, n(pind));
                a_temp(i, :) = mean(Boot);
                b_temp(:, :, i) = cov(Boot, 1);
            end
            
            % Compute estimates
            muhat = mean(a_temp, 1)';
            sighat = mean(b_temp, 3);
            
            % Generate MVN sample Y
            y = mvnrnd(muhat, sighat, m(pind));
            
            % Run test
            Reject(pind, mind) = KNNTEST(x2, y, alpha, k);
        end
    end
    
    Reject_all{qind} = Reject;
end

% Combine results
for qind = 1:B
    power = power + Reject_all{qind};
end
power = power / B;  % Average rejection rate

toc
disp('Power results (lambda=1-r version):');
disp(power);

N100 = [0.806 0.532 0.406 0.334 0.232 0.197 0.172 0.145 0.101];
N200 = [0.885 0.749 0.652 0.510 0.413 0.332 0.259 0.153 0.138];
N300 = [0.964 0.895 0.808 0.703 0.596 0.471 0.339 0.256 0.138];
N500 = [0.998 0.989 0.970 0.929 0.878 0.745 0.595 0.385 0.203];
N1000 = [1.000 1.000 1.000 1.000 0.994 0.982 0.907 0.725 0.370];

figure%save as Ratio_7_17_1.eps
plot(lambda,N100, 'LineWidth', 2)
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 9 6]); % 设置图形大小（宽6英寸，高4英寸）
hold on
plot(lambda,N200, 'LineWidth', 2)
plot(lambda,N300, 'LineWidth', 2)
plot(lambda,N500, 'LineWidth', 2)
plot(lambda,N1000, 'LineWidth', 2)
hold off
xlabel('lambda','FontSize', 16 )
ylabel('power','FontSize', 16)
legend("N=100","N=200","N=300","N=500","N=1000",'FontSize', 10)
title('Alternative','FontSize', 16)


%%
clear
tic

alpha = 0.05;
N = 1000;
lambda = 0.1:0.1:0.9;  % lambda = 1 - r
m = round((1 - lambda) * N);  % m = round(r*N)
n = N - m;             % n = round(lambda*N)
B = 100;
A = 100;
k = 3;
P = 2;
mu = zeros(1,P);
sig = eye(P);

% Preallocate results
power = zeros(length(lambda), length(P));
Reject_all = cell(B, 1);  % Store results from each B iteration

% Outer parfor loop for parallel processing
parfor qind = 1:B
    Reject = zeros(length(lambda), length(P));  % Store results per lambda and P
    
    for pind = 1:length(lambda)
        for mind = 1:length(P)
            % Generate uniform data X
          x = mvnrnd(mu, sig, N);
            x1 = x(1:n(pind), :);
            x2 = x((n(pind)+1):N, :);
            
          a_min = min(x1);
            a_max = max(x1);
            a_range = a_max - a_min;
            
            % Bootstrap
            a_min_boot = zeros(A, P(mind));
            a_range_boot = zeros(A, P(mind));
            for i = 1:A
                boot_idx = floor(unifrnd(1, n(pind)+1, n(pind), 1));
                boot_idx(boot_idx > n(pind)) = n(pind);
                boot_sample = x1(boot_idx, :);
                a_min_boot(i, :) = min(boot_sample);
                a_range_boot(i, :) = max(boot_sample) - a_min_boot(i, :);
            end
            
            % 生成 y
            mu_min = mean(a_min_boot);
            mu_range = mean(a_range_boot);
            y = zeros(m(pind), P(mind));
            for dim = 1:P(mind)
                y(:, dim) = unifrnd(mu_min(dim), mu_min(dim) + mu_range(dim), m(pind), 1);
            end
            
            % Run test
            Reject(pind, mind) = KNNTEST(x2, y, alpha, k);
        end
    end
    
    Reject_all{qind} = Reject;
end

% Combine results
for qind = 1:B
    power = power + Reject_all{qind};
end
power = power / B;  % Average rejection rate

toc
disp('Power results (lambda=1-r version):');
disp(power);
