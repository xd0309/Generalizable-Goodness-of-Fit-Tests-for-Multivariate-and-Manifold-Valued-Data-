%Multivariate: X from MVN, Y from MVN, under H0
%Variate sample size, fixed dimension

clear
tic

alpha = 0.05;

%N = 50;%Ratio_4_22_1.mat
%N = 100;%Ratio_4_22_2.mat
%N = 200;%Ratio_4_22_3.mat
N = 500;%Ratio_4_22_4.mat
%N = 1000;%Ratio_4_22_5.mat
lambda = 0.1:0.1:0.9;
n = round((lambda)*N);
m = N-n;
B = 1000;
A = 1000;

P = 2;
Reject = zeros(1,B);
k = 5;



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
        bsig = cov(x1,1);
        
        % 预分配数组替代细胞数组
        a_temp = zeros(A, P);
        b_temp = zeros(P, P, A);
        
        % 内部使用常规for循环
        for i = 1:A
            Boot = mvnrnd(amu, bsig, n(mind));
            a_temp(i,:) = mean(Boot,1);
            b_temp(:,:,i) = cov(Boot,1);
        end

        % 计算muhat和sighat
        muhat = mean(a_temp, 1);
        sighat = mean(b_temp, 3);

        % Simulate sample
        y = mvnrnd(muhat, sighat, n(mind));
        
        % Run test
        Reject(qind) = KNNTEST(x2,y,alpha,k);
    end
    power(mind) = mean(Reject);
end


toc
power

%save Ratio_4_2_5.mat
save Ratio_4_22_4.mat
p1 = [0.002 0.004 0.032 0.063 0.0146 0.185 0.180 0.183 0.251];
p2 = [0.004 0.011 0.019 0.059 0.124 0.122 0.120 0.130 0.138];
p3 = [0.003 0.012 0.04 0.041 0.088 0.08 0.054 0.042 0.01];
p4 = [0.046 0.04 0.047 0.053 0.059 0.052 0.066 0.067 0.086];
p5 = [0.001 0.014 0.027 0.053 0.065 0.069 0.047 0.025 0.006];

figure%Ratio_4_2_5.eps
plot(lambda,p1)
ylim([0,0.5])
hold on
t1 = [0 1];
t2 = [alpha alpha];
plot(lambda,p2)
plot(lambda,p3)
plot(lambda,p4)
plot(lambda,p5)
pl = line(t1,t2);
pl.Color = 'red';
hold off
xlabel('lambda')
ylabel('power')
legend("N=50","N=100","N=200","N=500","N=1000","significance level")
title("Level Test in Low Dimension")



%%  Alternative case Size test, lwo dimension
clear
tic
N = [50 100 200 500 1000];
lambda = 0.1:0.1:0.9;
alpha = 0.05;
A = 1000;
B = 1000;
P = 2;
reject = zeros(1,B);
k = 5;


parfor rind = 1:length(lambda)
    reject = zeros(1, B); % 预分配reject数组
    temp_power = zeros(1, length(N)); % 存储当前lambda下的power结果
    
    for nind = 1:length(N)
        n = round(lambda(rind)*N(nind));
        m = N(nind)-n;
        mu = zeros(1,P);
        sig = eye(P);
        
        for qind = 1:B
            x = mvnrnd(mu,sig,N(nind));
            x1 = x(1:n,:);
            x2 = x((n+1):N(nind),:);
            
            % 计算边界
            Ba = min(x1,[],'all');
            Bb = max(x1,[],'all');
            
            % 预分配数组
            a = zeros(A,1);
            b = zeros(A,1);
            
            % 内部使用常规for循环
            for i = 1:A
                Boot = unifrnd(Ba,Bb,m,P);
                a(i) = min(Boot,[],'all');
                b(i) = max(Boot,[],'all');
            end
            
            % 计算均值
            amean = mean(a);
            bmean = mean(b);
            
            % 模拟样本
            y = unifrnd(amean,bmean,n,P);
            
            % 运行测试
            reject(qind) = KNNTEST(x2,y,alpha,k);
        end
        
        temp_power(nind) = mean(reject);
    end
    
    power(rind,:) = temp_power;
end
toc
power

 save Ratio_4_22_6.mat

figure%Ratio_4_2_6.eps
hold on
for i =1:size(N,2)
plot(power(:,i))
end
hold off
xlabel('lambda (0.1-0.9)');
ylabel('Power');
title('Power Analysis for Different Sample Sizes');
legend("N=50","N=100","N=200","N=500","N=1000")

%% Higher Dimension, H0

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
                sighat = mean(b_temp, 3);
        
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
P2=[0.003 0.025 0.0543 0.075 0.062 0.064 0.046 0.011 0.002];
P4=[0.014 0.027 0.048 0.079 0.104 0.072 0.05 0.02 0.004];
P6=[0.01 0.027 0.049 0.083 0.094 0.08 0.045 0.027 0.003];
P8=[0.011 0.041 0.064 0.0102 0.0126 0.102 0.059 0.023 0.003];
P10=[0.006 0.026 0.061 0.103 0.104 0.103 0.048 0.021 0.007];
P20=[0.009 0.022 0.06 0.106 0.14 0.105 0.043 0.019 0.005];
P40=[0.004 0.014 0.05 0.133 0.233 0.17 0.066 0.021 0];
P60=[0.001 0.019 0.062 0.177 0.278 0.208 0.081 0.027 0.004];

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
%% Higher Dimension. HA


clear
tic

% Parameters
alpha = 0.05;
N = 200;
lambda = 0.1:0.1:0.9;
n = round(lambda*N);
m = N - n;
B = 1000;    % 实验重复次数
A = 1000;    % Bootstrap 次数
k = 5;     % kNN 参数
%P = 2:2:10;
P = [2 4 6 8 10 20];
%P = [100 150 200 250 300];

% Preallocate results
power = zeros(length(lambda), length(P));

parfor pind = 1:length(lambda)
    current_n = n(pind);
    current_m = m(pind);
    temp_power = zeros(1, length(P));
    
    for mind = 1:length(P)
        current_P = P(mind);
        mu = zeros(1, current_P);
        sig = eye(current_P);
        Reject = zeros(1, B);
        
        for qind = 1:B
            % 生成原始数据
            x = mvnrnd(mu, sig, N);
            x1 = x(1:current_n, :);
            x2 = x(current_n+1:end, :);
            
            % Bootstrap 估计每个维度的 min/max
            a_boot = zeros(A, current_P);  % 存储各维度最小值
            b_boot = zeros(A, current_P);  % 存储各维度最大值
            
            for i = 1:A
                Boot = x1(randi(current_n, [current_n, 1]), :);  % Bootstrap 重采样
                a_boot(i, :) = min(Boot, [], 1);
                b_boot(i, :) = max(Boot, [], 1);
            end
            
            % 取 Bootstrap 估计的 min/max 平均值
            a_est = mean(a_boot, 1);  % 各维度最小值的估计
            b_est = mean(b_boot, 1);  % 各维度最大值的估计
            
            % 从均匀分布 U(a_est, b_est) 生成 y
            y = zeros(current_m, current_P);
            for j = 1:current_P
                y(:, j) = unifrnd(a_est(j), b_est(j), [current_m, 1]);
            end
            
            % 执行 kNN 检验
            Reject(qind) = KNNTEST(x2, y, alpha, k);
        end
        
        temp_power(mind) = mean(Reject);
    end
    
    power(pind, :) = temp_power;
end

toc
disp(power);

save Ratio_4_22_7.mat

figure%Ratio_4_22_7.eps
plot(lambda,power(:,1))
hold on
plot(lambda,power(:,2))
plot(lambda,power(:,3))
plot(lambda,power(:,4))
plot(lambda,power(:,5)) 
plot(lambda,power(:,6))
hold off
xlabel('lambda')
ylabel('power')
legend("d=2","d=4","d=6","d=8","d=10","d=20")
%legend("d=2","d=5","d=10","d=15","d=20","d=25","d=30","significance level")
title('Under HA')

