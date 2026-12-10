%Size test for PJN vs PSD

clear
tic

N = 200:50:500; %Size_Wish_6_12_2.mat
lambda = 0.7;
B = 1000;
A = 1000;
k = 3;
alpha = 0.05;
mu = [0 0 1];
K = 3;


sK=zeros(1,B);


rejectK = zeros(1,B);
mind = 3;
i = 2;
l = 1;
pind = 4;

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

parfor mind = 1:length(N)
    current_N = N(mind);
    current_n = round(current_N * lambda);
    m = current_N - current_n;
    x = powerspherernd2(mu,K,current_N);
    x1 = x(1:current_n,:);
    x2 = x(current_n+1:current_N,:);
    n1 = size(x1,1);
    n2 = size(x2,1);
    [muhat, khat] = powerspheremle(x1);
    ahat = cell(A,1);
    bhat = zeros(A,1);
    for i = 1:A
        Boot = powerspherernd2(muhat,khat,current_n);
        [ahat{i}, bhat(i)] = powerspheremle(Boot);
    end
    % Estimation
    amat= cell2mat(ahat);
    muA = mean(amat);
    kA = mean(bhat);

        % 测试
    rejectK = zeros(1, B);
    rejectE = zeros(1, B);


    for pind = 1:B

        y = powerspherernd2(muA,kA,current_n);
        [rejectK(pind)] = KNNTEST(x2,y,alpha,k);
        [rejectE(pind)] = etest_mv(x2,y,A,alpha);

    end

    powerK(mind)=mean(rejectK);
    powerE(mind)=mean(rejectE);

end
toc

powerK
powerE


% figure
% plot(N,powerK,"b")
% hold on
% plot(N,powerE,"g")
% xlabel('sample size')
% ylabel('power')
% ylim([0,0.2])
% t1 = [100 300];
% t2 = [alpha alpha];
% pl = line(t1,t2);
% pl.Color = 'red';
% hold off
% legend("KNN","Energy","significance level")
% title("Varied Sample Size Under Null Case")

powerK = [0.0300 0.0020    0.0070    0.0020    0.0140  0.0140    0.0040];
powerE = [0.0080 0.0020    0.0010    0    0.0090   0.0020    0.0060];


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


save Size_PJNvsPSD_6_16_1.mat