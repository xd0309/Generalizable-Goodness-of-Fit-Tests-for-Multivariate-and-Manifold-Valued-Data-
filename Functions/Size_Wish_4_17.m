% X wishart, Y wishart, applying permutation to do estimation.
% Varied sample size n
% Applying parametrix bootstrap for parameter estimation.
% Euclidean distance.

%Size_Wish_4_17_1.mat contains Energy size which looks good.
%Size_Wish_4_17_2.mat contains KNN size which looks good.
%Size_Wish_4_17_3.mat contains KNN size which looks better.
%Size_Wish_4_17_4.mat contains KNN size which looks better.
%Size_Wish_4_17_5.mat contains KNN size which looks better.
clear
tic
sigma = [3 6;6 15];
%sigma = SPD(2);

df = 3;
N = [100 200 300 400 500 800 1000];
lambda = 0.7;
B = 100;
A = 100;
k = 3;
alpha = 0.05;

sK = zeros(1,B);
powerK = zeros(1,length(N));
powerE = zeros(1,length(N));
rejectK = zeros(1,B);
rejectE = zeros(1,B);
% mind = 2;
% ind = 2;
% pind = 2;
% i = 2;

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

parfor mind = 1:length(N)
    x=zeros(2,2,N(mind));
    y=zeros(2,2,m(mind));    
    U=zeros(2,2,N(mind));
    V=zeros(N(mind),3);
    Xv=zeros(N(mind),3);
    for ind = 1:N(mind)
        current_n = round(N(mind)*lambda);
        m = N(mind)- current_n;
        x(:,:,ind) = wishrnd(sigma,df);
        U(:,:,ind) = logm(x(:,:,ind));
        V(ind,:) = vecd2(U(:,:,ind));
        Xv(ind,:) = vecd2(x(:,:,ind));
    end
    x1 = x(:,:,1:current_n);
    x2 = x(:,:,(current_n+1):end);
    Xv1 = Xv(1:current_n,:);
    Xv2 = Xv((current_n+1):end,:);
    n1 = size(Xv1,1);
    n2 = size(Xv2,1);
    V1 = V(1:(1-r)*N(mind),:);
    V2 = V((current_n+1):end,:);
    muhat = mean(V1);
    sighat = cov(V1,1);
    dfhat = zeros(1,A);
    Vopt = cell(1,A);    
    Xvl = zeros(2,2,n1);
    [Cov, optimal_df] = estimate_wishart_mle(x1);
    % Bootstrap
    for i = 1:A
        Boot = zeros(2,2, current_n);
        for j = 1:n1
            Boot(:,:,j) = wishrnd(Cov,optimal_df);
        end
        [Vopt{i}, dfhat(i)] = estimate_wishart_mle(Boot);        
    end
    dfhatm = mean(dfhat);
    Voptm = get_mean_of_matrices(Vopt);
    Y = zeros(2,2,m);
    Wv = zeros(m,3);
    
    for pind = 1:B
        for cind = 1:m
            Y(:,:,cind) = wishrnd(Voptm,dfhatm);
            Wv(cind,:) = vecdS2(Y(:,:,cind));
        end
        [rejectK(pind)] = KNNTEST(Xv2,Wv,alpha,k);
        [rejectE(pind)] = etest_new(Xv2,Wv,A,alpha);
    end
    powerK(mind) = mean(rejectK);
    powerE(mind) = mean(rejectE);

end

toc
powerK
powerE

%save Size_Wish_4_17_5.mat 

powerE = [0.096 0.078 0.023 0.01 0.02 0.011 0.008];
powerK = [0.023 0.09 0.017 0.013 0.005 0.033 0.019];

figure
ylim([0,0.2])
hold on
t1 = [50 1000];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'green';
plot(N,powerE,'b')
plot(N,powerK,'r')
hold off
xlabel('N')
ylabel('power')
title("df = 3")
legend('significance level','Energy','KNN')


%%

disp('PowerK:'); disp(powerK);
disp('PowerE:'); disp(powerE);