% Bivariate: X and Y both from MVUniform, under H0
%Variate sample size, fixed dimension

clear
tic

alpha = 0.05;
N = 2000;
lambda = 0.1:0.1:0.9;
m = round((1 - lambda) * N);
n = N - m;
B = 1000;
A = 1000;
k = 3;
P = 2;

% 初始化结果变量
power = zeros(length(lambda), length(P));  % 修复：变量名统一为 power
Reject_all = cell(B, 1);  % 显式预存结果

parfor qind = 1:B
    Reject = zeros(length(lambda), length(P));
    
    for pind = 1:length(lambda)
        for mind = 1:length(P)
            % 生成数据
            x = unifrnd(0, 1, N, P(mind));
            x1 = x(1:n(pind), :);
            x2 = x((n(pind)+1):N, :);
            
            % 参数估计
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
            
            % 确保输入为 double 并调用检验
            Reject(pind, mind) = KNNTEST(double(x2), double(y), alpha, k);
        end
    end
    Reject_all{qind} = Reject;
end

% 合并结果
for qind = 1:B
    power = power + Reject_all{qind};
end
power = power / B;

toc
disp('Power results:');
disp(power);


N100 = [0.859 0.327 0.159 0.114 0.073 0.06 0.063 0.077 0.066];
N200 = [0.637 0.212 0.09 0.069 0.071 0.057 0.063 0.068 0.068];
N300 = [0.508 0.141 0.083 0.055 0.066 0.058 0.051 0.051 0.064];
N500 = [0.360 0.104 0.052 0.068 0.065 0.058 0.060 0.066 0.05];
N1000 = [0.192 0.078 0.053 0.055 0.056 0.060 0.063 0.046 0.049];
N2000 = [0.126 0.062 0.049 0.05 0.061 0.051 0.054 0.053 0.051];


figure%save as Ratio_7_16_1.eps
plot(lambda,N100, 'LineWidth', 2)
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 8 6]); % 设置图形大小（宽6英寸，高4英寸）
hold on
plot(lambda,N200, 'LineWidth', 2)
plot(lambda,N300, 'LineWidth', 2)
plot(lambda,N500, 'LineWidth', 2)
plot(lambda,N1000, 'LineWidth', 2)
t1 = [0 1];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
xlabel('lambda','FontSize', 16)
ylabel('power','FontSize', 16)
legend("N=100","N=200","N=300","N=500","N=1000","significance level",'FontSize', 16)
title('Multivariate Uniform','FontSize', 16)


%% Bivariate: X and Y both from MVN, under H0
%Variate sample size, fixed dimension

clear
tic

alpha = 0.05;
N = 500;
lambda = 0.1:0.1:0.9;  % lambda = 1 - r
m = round((1 - lambda) * N);  % m = N - n = round(r*N)
n = N - m;                 % n = round(lambda*N)
B = 1000;
A = 1000;
k = 3;
P = 2;
mu = zeros(1,P);
sig = eye(P);

% Preallocate results
power = zeros(length(lambda), length(P));
Reject_all = cell(B, 1);

% Outer parfor loop for parallel processing
parfor qind = 1:B
    Reject = zeros(length(lambda), length(P));
    
    for pind = 1:length(lambda)
        for mind = 1:length(P)
            % Generate data
            x = mvnrnd(mu, sig, N);
            x1 = x(1:n(pind), :);
            x2 = x((n(pind)+1):N, :);
            
            % Bootstrap estimation
            Ba = mean(x1);
            Bb = cov(x1, 1);
            
            % Vectorized bootstrap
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
            
            % Generate y sample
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
power = power / B;

toc
disp('Power results (lambda=1-r version):');
disp(power);

N100 = [0.602 0.272 0.155 0.134 0.084 0.087 0.081 0.09 0.085];
N200 = [0.46 0.20 0.16 0.10 0.10 0.06 0.011 0.068 0.068];
N300 = [0.34 0.158 0.11 0.09 0.097 0.068 0.072 0.063 0.061];
N500 = [0.255 0.112 0.107 0.082 0.065 0.054 0.064 0.045 0.065];
N1000 = [0.184 0.095 0.072 0.068 0.062 0.066 0.055 0.061 0.051];

figure%save as Ratio_7_16_1.eps
plot(lambda,N100, 'LineWidth', 2)
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 8 6]); % 设置图形大小（宽6英寸，高4英寸）
hold on
plot(lambda,N200, 'LineWidth', 2)
plot(lambda,N300, 'LineWidth', 2)
plot(lambda,N500, 'LineWidth', 2)
plot(lambda,N1000, 'LineWidth', 2)
t1 = [0 1];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
xlabel('lambda','FontSize', 16)
ylabel('power','FontSize', 16)
legend("N=100","N=200","N=300","N=500","N=1000","significance level",'FontSize', 16)
title('Multivariate Normal','FontSize', 16)


%% Multivariate: X and Y both from MVUniform, under H0
% Variate sample size, fixed dimension



clear
tic

alpha = 0.05;
N = 1000;
lambda = 0.1:0.1:0.9;
m = round((1 - lambda) * N);
n = N - m;
B = 1000;
A = 1000;
k = 3;
P = 25;

% 初始化结果变量
power = zeros(length(lambda), length(P));  % 修复：变量名统一为 power
Reject_all = cell(B, 1);  % 显式预存结果

parfor qind = 1:B
    Reject = zeros(length(lambda), length(P));
    
    for pind = 1:length(lambda)
        for mind = 1:length(P)
            % 生成数据
            x = unifrnd(0, 1, N, P(mind));
            x1 = x(1:n(pind), :);
            x2 = x((n(pind)+1):N, :);
            
            % 参数估计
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
            
            % 确保输入为 double 并调用检验
            Reject(pind, mind) = KNNTEST(double(x2), double(y), alpha, k);
        end
    end
    Reject_all{qind} = Reject;
end

% 合并结果
for qind = 1:B
    power = power + Reject_all{qind};
end
power = power / B;

toc
disp('Power results:');
disp(power);

P5 = [0.119 0.062 0.063 0.06 0.052 0.062 0.048 0.055 0.062];
P10 = [0.103 0.063 0.052 0.055 0.046 0.065 0.038 0.046 0.065];
P15 = [0.095 0.048 0.05 0.045 0.052 0.052 0.061 0.046 0.061];
P20 = [0.075 0.057 0.044 0.054 0.061 0.040 0.052 0.058 0.048];
P25 = [0.108 0.065 0.052 0.049 0.050 0.045 0.047 0.053 0.051];
P30 = [0.111 0.066 0.043 0.054 0.057 0.059 0.048 0.060 0.05];


figure

plot(lambda,P5)
hold on
plot(lambda,P10)
plot(lambda,P15)
plot(lambda,P20)
plot(lambda,P25)
plot(lambda,P30)
hold off
xlabel('lambda')
ylabel('power')
%legend("d=50","d=100","d=150","d=200","d=250","d=300")
legend("d=5","d=10","d=15","d=20","d=25","d=30")
title('N=1000')


%% multivariate: X and Y both from MVN, under H0
%Variate sample size, fixed dimension

clear
tic

alpha = 0.05;
N = 1000;
lambda = 0.1:0.1:0.9;  % lambda = 1 - r
m = round((1 - lambda) * N);  % m = N - n = round(r*N)
n = N - m;                 % n = round(lambda*N)
B = 100;
A = 100;
k = 3;
P = 3;
mu = zeros(1,P);
sig = eye(P);

% Preallocate results
power = zeros(length(lambda), length(P));
Reject_all = cell(B, 1);

% Outer parfor loop for parallel processing
parfor qind = 1:B
    Reject = zeros(length(lambda), length(P));
    
    for pind = 1:length(lambda)
        for mind = 1:length(P)
            % Generate data
            x = mvnrnd(mu, sig, N);
            x1 = x(1:n(pind), :);
            x2 = x((n(pind)+1):N, :);
            
            % Bootstrap estimation
            Ba = mean(x1);
            Bb = cov(x1, 1);
            
            % Vectorized bootstrap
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
            
            % Generate y sample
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
power = power / B;

toc
disp('Power results (lambda=1-r version):');
disp(power);


P5 = [0.665 0.274 0.164 0.12 0.109 0.08 0.069 0.05 0.05];
P10 = [0.991 0.68 0.426 0.257 0.167 0.113 0.102 0.077 0.062];
P15 = [1.00 0.943 0.631 0.409 0.251 0.180 0.135 0.097 0.071];
P20 = [1.00 0.993 0.878 0.608 0.389 0.266 0.193 0.125 0.094];
P25 = [1.00 1.00 0.965 0.790 0.522 0.380 0.216 0.146 0.081];
P30 = [1.00 1.00 1.00 0.897 0.691 0.443 0.279 0.173 0.100];
