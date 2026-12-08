%Wishart Under H0，fixed degree of freedom, varied sample size
clear
tic

% 参数设置
sigma = [3 6; 6 15];
%sigma = eye(2);
df = 3;
%N = [50 100 150 200]; %Size_Wish_6_12_1.mat
%N = [100 150 200 250 300]; %Size_Wish_6_12_2.mat

%N = 200:200:1000;
N = 200:50:500;
lambda = 0.7;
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
        rejectE(pind) = etest_new(Xv2, Wv, A, alpha);
    end
 
    % 计算power
    powerK(mind) = mean(rejectK);
    powerE(mind) = mean(rejectE);
end

toc

disp('KNN Power:');
disp(powerK);
disp('Energy Test Power:');
disp(powerE);


powerK =  [0.0860 0.0310    0.0240    0.0660    0.0390    0.0260    0.018 ];
powerE = [ 0.0040    0.0640    0.0390    0.0090    0.0140    0.0220    0.0240];

figure
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 8 6]); % 设置图形大小（宽6英寸，高4英寸）
hold on
plot(N,powerE,"green", 'LineWidth', 2)
plot(N,powerK,"blue", 'LineWidth', 2)
ylim([0,0.2])
t1 = [200 500];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
xlabel('sample size','FontSize', 16)
ylabel('power','FontSize', 16)
title("Null Case",'FontSize', 16)
legend("Engergy",'KNN','significance level','FontSize', 16)


save Size_Wish_7_14_1.mat

%% Wishart Under H0，variate degree of freedom, fixed sample size
clear
tic

% 参数设置
sigma = [3 6; 6 15];
%sigma = eye(2);
df = 2:2:10;
current_N = 500;
lambda = 0.3;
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
        rejectE(pind) = etest_new_DeepSeek(Xv2, Wv, A, alpha);
    end

    % 计算power
    powerK(mind) = mean(rejectK);
    powerE(mind) = mean(rejectE);
end

toc

powerK
powerE

save Size_Wish_7_14_2.mat

figure
hold on
plot(N,powerE,"green")
plot(N,powerK,"blue")
ylim([0,0.2])
t1 = [0 1000];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
xlabel('dimension')
ylabel('power')
title("Null Case")
legend("Engergy",'KNN','significance level')