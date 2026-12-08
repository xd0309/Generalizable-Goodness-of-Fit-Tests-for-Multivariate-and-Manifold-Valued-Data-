%Wishart Under H0，fixed degree of freedom, varied sample size
clear
tic

% 参数设置
sigma = [3 6; 6 15];
df = 3;
N = [50 100 150 200]; %Size_Wish_6_12_1.mat
N = [100 150 200 250 300]; %Size_Wish_6_12_2.mat
lambda = 0.5;
B = 1000;
A = 1000;
k = 3;
alpha = 0.05;

% 预分配结果数组
powerK = zeros(1, length(N));
powerE = zeros(1, length(N));

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

parfor mind = 1:length(N)
    % 当前样本量
    current_N = N(mind);
    current_n = round(current_N * lambda);
    m = current_N - current_n;

    % 预分配数组
    x = zeros(2, 2, current_N);
    U = zeros(2, 2, current_N);
    V = zeros(current_N, 3);
    Xv = zeros(current_N, 3);

    % 生成数据
    for ind = 1:current_N
        x(:, :, ind) = wishrnd(sigma, df);
        U(:, :, ind) = logm(x(:, :, ind));
        V(ind, :) = vecd2(U(:, :, ind));
        Xv(ind, :) = vecd2(x(:, :, ind));
    end

    % 分割数据集
    Xv1 = Xv(1:current_n, :);
    Xv2 = Xv((current_n+1):end, :);
    n1 = size(Xv1, 1);
    n2 = size(Xv2, 1);
    V1 = V(1:current_n, :);

    % 估计参数
    [Cov, optimal_df] = estimate_wishart_mle(x(:, :, 1:current_n));

    % Bootstrap
    dfhat = zeros(1, A);
    Vopt = cell(1, A);

    for i = 1:A
        Boot = zeros(2, 2, current_n);
        for j = 1:current_n
            Boot(:, :, j) = wishrnd(Cov, optimal_df);
        end
        [Vopt{i}, dfhat(i)] = estimate_wishart_mle(Boot);
    end

    dfhatm = mean(dfhat);
    Voptm = get_mean_of_matrices(Vopt);

    % 测试
    rejectK = zeros(1, B);
    rejectE = zeros(1, B);

    for pind = 1:B
        % 生成测试数据
        Y = zeros(2, 2, m);
        Wv = zeros(m, 3);
        for cind = 1:m
            Y(:, :, cind) = wishrnd(Voptm, dfhatm);
            Wv(cind, :) = vecdS2(Y(:, :, cind));
        end

        % 执行测试
        rejectK(pind) = KNNTEST(Xv2, Wv, alpha, k);
        rejectE(pind) = etest_new(Xv, Wv, A, alpha);
    end

    % 计算power
    powerK(mind) = mean(rejectK);
    powerE(mind) = mean(rejectE);
end

toc

powerK
powerE

figure
plot(N,powerK,"b")
hold on
plot(N,powerE,"g")
xlabel('sample size')
ylabel('power')
ylim([0,0.2])
t1 = [100 300];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
legend("KNN","Energy","significance level")
title("Varied Sample Size Under Null Case")

save Size_Wish_6_12_2.mat

%% Wishart Under H0，variate degree of freedom, fixed sample size
clear
tic

% 参数设置
sigma = [3 6; 6 15];
df = 2:1:10;
current_N = 200;
lambda = 0.5;
B = 1000;
A = 1000;
k = 3;
alpha = 0.05;

% 预分配结果数组
powerK = zeros(1, length(current_N));
powerE = zeros(1, length(current_N));

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

parfor mind = 1:length(df)
    % 当前样本量
    current_df = df(mind);
    current_n = current_N * lambda;
    m = current_N - current_n;

    % 预分配数组
    x = zeros(2, 2, current_N);
    U = zeros(2, 2, current_N);
    V = zeros(current_N, 3);
    Xv = zeros(current_N, 3);

    % 生成数据
    for ind = 1:current_N
        x(:, :, ind) = wishrnd(sigma, current_df);
        U(:, :, ind) = logm(x(:, :, ind));
        V(ind, :) = vecd2(U(:, :, ind));
        Xv(ind, :) = vecd2(x(:, :, ind));
    end

    % 分割数据集
    Xv1 = Xv(1:current_n, :);
    Xv2 = Xv((current_n+1):end, :);
    n1 = size(Xv1, 1);
    n2 = size(Xv2, 1);
    V1 = V(1:current_n, :);

    % 估计参数
    [Cov, optimal_df] = estimate_wishart_mle(x(:, :, 1:current_n));

    % Bootstrap
    dfhat = zeros(1, A);
    Vopt = cell(1, A);

    for i = 1:A
        Boot = zeros(2, 2, current_n);
        for j = 1:current_n
            Boot(:, :, j) = wishrnd(Cov, optimal_df);
        end
        [Vopt{i}, dfhat(i)] = estimate_wishart_mle(Boot);
    end

    dfhatm = mean(dfhat);
    % disp('dfhat:');
    % disp(dfhat);
    disp('dfhatm:');
    disp(dfhatm);

    Voptm = get_mean_of_matrices(Vopt);

    % 测试
    rejectK = zeros(1, B);
    rejectE = zeros(1, B);

    for pind = 1:B
        % 生成测试数据
        Y = zeros(2, 2, m);
        Wv = zeros(m, 3);
        for cind = 1:m
            Y(:, :, cind) = wishrnd(Voptm, dfhatm);
            Wv(cind, :) = vecdS2(Y(:, :, cind));
        end

        % 执行测试
        rejectK(pind) = KNNTEST(Xv2, Wv, alpha, k);
        rejectE(pind) = etest_new(Xv, Wv, A, alpha);
    end

    % 计算power
    powerK(mind) = mean(rejectK);
    powerE(mind) = mean(rejectE);
end

toc

powerK
powerE

figure
plot(df,powerK,"b")
hold on
plot(df,powerE,"g")
xlabel('sample size')
ylabel('power')
ylim([0,0.2])
t1 = [2 10];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
legend("KNN","Energy","significance level")
title("Varied degree of freedom Under Null Case")


save Size_Wish_6_12_3.mat