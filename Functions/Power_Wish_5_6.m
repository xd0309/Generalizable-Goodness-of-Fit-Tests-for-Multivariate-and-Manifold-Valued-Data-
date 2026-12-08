%2-D Manifold Study with variate sample size.
%X from Wishart, Y from lognormal.
%Euclidean Distance.
%Using parametric bootstrap for estimation

%Ignore n = 70
clear
tic
sigma = [3 6;6 15];
%sigma = SPD(2);
%df = [2 3 4 5 6 7 8];

n = 100;
r = 0.5;
m = r*n;
B = 1000;
A = 1000;
k = 5;
alpha = 0.05;

for mind = 1:length(n)
    x=zeros(2,2,n(mind));
    U=zeros(2,2,n(mind));
    V=zeros(n(mind),3);
    Xv=zeros(n(mind),3);
    for ind = 1:n(mind)
        x(:,:,ind) = wishrnd(sigma,df);%Power_Wish_3_20_3.mat
        %x(:,:,ind) = wishrnd(sigma,df(mind))/df(mind);%Power_Wish_3_20_1.mat
        U(:,:,ind) = logm(x(:,:,ind));
        V(ind,:) = vecd2(U(:,:,ind));
        Xv(ind,:) = vecd2(x(:,:,ind));
    end
    Xv2 = Xv((1-r)*n(mind)+1:n(mind),:);
    V1 = V(1:(1-r)*n(mind),:);
    V2 = V(((1-r)*n(mind)+1):n(mind),:);
    % Bootstrap
    V1perm = zeros((1-r)*n(mind),3);
    a = mean(V1);
    b = cov(V1,1);
    ahat = cell(A,1);
    bhat = cell(A,1);
    parfor i = 1:A
        Boot = mvnrnd(a,b,m(mind));
        ahat{i} = mean(Boot);
        bhat{i} = cov(Boot);
    end
    % Estimation
    amat= cell2mat(ahat);
    muhat = mean(amat);

    sum_matrix = zeros(3,3);

    % Loop through each cell array and add the matrices together
    for l = 1:numel(bhat)
        current_cell = bhat{l};
        sighat = sum_matrix+current_cell;
        sum_matrix = sighat;
    end
    sighat = sighat/A;
    for pind = 1:B
        S = mvnrnd(muhat,sighat,m(mind));
        R = dataexp(S);
        for ind = 1:m(mind)
            Rv(ind,:) = vecd2(R(:,:,ind));
        end
        [Reject(pind), sK(pind)] = KNNTEST(Xv2,Rv,alpha,k);
        [rejectE(pind)] = etest_mv(Xv2,Rv,A,alpha);

    end
    powerK(mind)=mean(Reject);
    powerE(mind)=mean(rejectE);


end
toc
powerK
powerE

K = [0.147 0.141 0.98 0.996];
E = [0.08 0.01 0.4 0.819];
N = [50 100 150 200];

figure
plot(df,powerK,"r")
hold on
plot(df,powerE,"b")
hold off
xlabel('n1')
ylabel('power')
legend('KNN','Energy')


save Power_Wish_5_6_1.mat 
