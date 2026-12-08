%Multivariate scenario under HA, X from MVUniform, Y from MVN
%Variate sample size and dimensionality
clear
k = 3;
A = 100;
B = 100;
lambda = 0.7;
N = [50 100 150 200];
alpha = 0.05;
d = [2 4 6 8 10 20];

powerE = zeros(length(d), length(N));
powerK = zeros(length(d), length(N));

tic

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

parfor pind = 1:length(d)
    current_d = d(pind);
    temp_rejectE = zeros(1, length(N));
    temp_rejectK = zeros(1, length(N));

    for qind = 1:length(N)
        current_n = round(N(qind)*lambda);
        rejectE_local = zeros(1, B);
        rejectK_local = zeros(1, B);
        sK_local = zeros(1, B);

        for cind = 1:B
            % 生成数据
            x = unifrnd(-1, 1, N(qind), current_d);
            x1 = x(1:current_n, :);
            x2 = x((current_n+1):end, :);

            % 计算统计量
            Ba = mean(x1);
            Bb = cov1para(x);
            %Emu = mean(x1);
            %Esig = cov1para(x);

            a = zeros(A, current_d);
            b = zeros(current_d, current_d, A);

            % 使用数组操作替代cell数组
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, current_n);
                a(i, :) = mean(Boot);
                b(:, :, i) = cov1para(Boot);
            end

            % 计算估计值
            muhat = mean(a, 1)';
            log_b = zeros(size(b));
            for i = 1:A
                log_b(:,:,i) = logm(b(:,:,i));  % 矩阵对数
            end
            sighat = expm(mean(log_b, 3));

            % 模拟样本
            y = mvnrnd(muhat', sighat, current_n);
            %y_E = mvnrnd(Emu, Esig, current_n);
            [rejectK_local(cind), sK_local(cind)] = KNNTEST(x2,y,alpha,k);
            rejectE_local(cind) = etest_new(x2,y,A,alpha);
        end

        temp_rejectE(qind) = mean(rejectE_local);
        temp_rejectK(qind) = mean(rejectK_local);
    end

    powerE(pind, :) = temp_rejectE;
    powerK(pind, :) = temp_rejectK;
end

toc
powerK
powerE

save KvsE_6_11_1.mat

figure
hold on
plot(d,powerE(:,4))
plot(d,powerK(:,4))
hold off
xlabel('dimension')
ylabel('power')
title("Alternative Case")
legend("Engergy",'KNN')

%% Multivariate scenario under H0, X and Y both from MVN
%Variate sample size and dimensionality

clear
k = 3;
A = 1000;
B = 1000;
lambda = 0.7;
N = [50 100 150 200];
alpha = 0.05;
d = [2 4 6 8 10 20];

powerE = zeros(length(d), length(N));
powerK = zeros(length(d), length(N));

tic

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

parfor pind = 1:length(d)
    current_d = d(pind);
    temp_rejectE = zeros(1, length(N));
    temp_rejectK = zeros(1, length(N));

    for qind = 1:length(N)
        current_n = round(N(qind)*lambda);
        rejectE_local = zeros(1, B);
        rejectK_local = zeros(1, B);
        sK_local = zeros(1, B);

        for cind = 1:B
            % 生成数据
            mu = zeros(current_d,1);
            sig = eye(current_d);
            x = mvnrnd(mu,sig,N(qind));
            x1 = x(1:current_n, :);
            x2 = x((current_n+1):end, :);

            % 计算统计量
            Ba = mean(x1);
            Bb = cov1para(x1);

            a = zeros(A, current_d);
            b = zeros(current_d, current_d, A);

            % 使用数组操作替代cell数组
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, current_n);
                a(i, :) = mean(Boot);
                b(:, :, i) = cov1para(Boot);
            end

            % 计算估计值
            muhat = mean(a, 1)';
            log_b = zeros(size(b));
            for i = 1:A
                log_b(:,:,i) = logm(b(:,:,i));  % 矩阵对数
            end
            sighat = expm(mean(log_b, 3));

            % 模拟样本
            y = mvnrnd(muhat', sighat, current_n);
            [rejectK_local(cind), sK_local(cind)] = KNNTEST(x2,y,alpha,k);
            rejectE_local(cind) = etest_new(x,y,A,alpha);
        end

        temp_rejectE(qind) = mean(rejectE_local);
        temp_rejectK(qind) = mean(rejectK_local);
    end

    powerE(pind, :) = temp_rejectE;
    powerK(pind, :) = temp_rejectK;
end

toc
powerK
powerE

figure
hold on
plot(d,powerE(:,4),"green")
plot(d,powerK(:,4),"blue")
ylim([0,0.2])
t1 = [0 20];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
xlabel('dimension')
ylabel('power')
title("Null Case")
legend("Engergy",'KNN','significance level')

save KvsE_6_11_2.mat











