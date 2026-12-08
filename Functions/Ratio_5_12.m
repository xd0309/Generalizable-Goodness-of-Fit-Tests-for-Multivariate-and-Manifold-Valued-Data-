% Higher Dimension, H0

clear
tic

alpha = 0.05;

%N = 50;%Ratio_4_22_1.mat
%N = 100;%Ratio_4_22_2.mat
N = 200;%Ratio_4_22_3.mat
%N = 50;%Ratio_4_22_4.mat
%N = 1000;%Ratio_4_22_5.mat
lambda = 0.1:0.1:0.9;
n = round((lambda)*N);
m = N-n;
B = 1000;
A = 1000;

P = 60;
Reject = zeros(1,B);
k = 5;

% mind = 5;
% qind = 3;
% i = 2;
%
parfor mind = 1:length(lambda)
    mu = zeros(P,1);
    sig = eye(P);
    Reject = zeros(1,B); % 预分配Reject数组

    for qind = 1:B
        x = mvnrnd(mu,sig,N);
        x1 = x(1:n(mind),:);
        x2 = x((n(mind)+1):N,:);

        % 计算均值和协方差
        amu = mean(x1);
        bsig = cov1para(x1);


        % 预分配数组替代细胞数组
        a_temp = zeros(A, P);
        b_temp = zeros(P, P, A);

        % 内部使用常规for循环
        for i = 1:A
            Boot = mvnrnd(amu, bsig, n(mind));
            a_temp(i,:) = mean(Boot,1);
            b_temp(:,:,i) = cov1para(Boot);
        end

        % 计算muhat和sighat
        muhat = mean(a_temp, 1);
        %对数欧几里得回归计算sighat
        log_b = zeros(size(b_temp));
        for i = 1:A
            log_b(:,:,i) = logm(b_temp(:,:,i));  % 矩阵对数
        end
        sighat = expm(mean(log_b, 3));          % 矩阵指数
         %sighat = mean(b_temp, 3);

        % Simulate sample
        y = mvnrnd(muhat, sighat, n(mind));

        % Run test
        Reject(qind) = KNNTEST(x2,y,alpha,k);
    end
    power(mind) = mean(Reject);
end


toc
power

alpha = 0.05;
lambda = 0.1:0.1:0.9;
P2=[0.008 0.021 0.053 0.08 0.075 0.073 0.036 0.021 0.003];
P4=[0.005 0.036 0.069 0.089 0.091 0.074 0.038 0.017 0.003];
P6=[0.015 0.025 0.051 0.085 0.106 0.084 0.048 0.026 0.004];
P8=[0.013 0.032 0.053 0.089 0.0104 0.1 0.046 0.023 0.008];
P10=[0.008 0.03 0.048 0.098 0.131 0.092 0.039 0.026 0.006];
P20=[0.008 0.021 0.051 0.119 0.169 0.127 0.036 0.002 0.01];
P40=[0.001 0.022 0.068 0.127 0.213 0.156 0.059 0.02 0.004];
P60=[0.001 0.02 0.06 0.175 0.275 0.193 0.09 0.037 0.006];

figure%save as Ratio_4_20_5.eps
plot(lambda,P2)
hold on
plot(lambda,P4)
plot(lambda,P6)
plot(lambda,P8)
plot(lambda,P10)
plot(lambda,P20)
ylim([0,0.2])
t1 = [0 1];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
xlabel('lambda')
ylabel('power')
legend("d=2","d=4","d=6","d=8","d=10","d=20","significance level")
title('Under H0')