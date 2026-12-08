%2-D Manifold Study with variate degree of freedom.
%X from Wishart, Y from lognormal.
%Euclidean Distance.
clear
tic
sigma = [3 6;6 15];
%df = [2 5 10 15 20];
%df = [2 3 4 5 10 15];

%KvsE_Max_6_15_4.mat
% n = 200;
% A = 2000;


%KvsE_Max_6_15_5.mat
n = 300;
A = 1000;

m = 2*n;
B = 2000;

df = [3 5 10 20];
%r = 50;

%r = 10;%KvsE_SPD_6_15_11.mat
%r = 1; %KvsE_SPD_6_15_10.mat
r = 20;%KvsE_SPD_6_15_12.mat
%r = 50;%KvsE_SPD_6_15_13.mat
y = cell(1,r);
k = 3;

alpha = 0.05;

% r1 = zeros(1,length(df));
for mind = 1:length(df)


    X=zeros(2,2,n);
    U=zeros(2,2,n);
    V=zeros(n,3);
    Xv=zeros(n,3);


    for ind = 1:n
        X(:,:,ind) = wishrnd(sigma,df(mind))/df(mind);
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecd2(U(:,:,ind));
        Xv(ind,:) = vecd2(X(:,:,ind));
    end
    muhat = mean(V);
    sigmahat = cov(V,1);
    for pind = 1:B

        for rind = 1:r
            S{rind} = mvnrnd(muhat,sigmahat,m);
            R{rind} = dataexp(S{rind});
            Rv{rind} = zeros(m,3);
            for ind = 1:m
                Rv{rind}(ind,:) = vecd2(R{rind}(:,:,ind));

            end

            [reject(rind) sK(rind)] = KNNTEST(Xv,Rv{rind},alpha,k);
            
        end
        [rejectE(pind)] = etest_mv(Xv,Rv{rind},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r),0,1));

    end
    powerE(mind)=mean(rejectE);
    powerMax(mind)=mean(RMax);

end
toc
powerE
powerMax

save KvsE_SPD_6_15_12.mat

r50 = [0.9890 0.1855 0.0015 0.0050];
r20 = [0.9990 0.5455 0.0095 0.0035];
r10 = [0.9165 0.2930 0.0175 0.0025];
r1 = [0.7720 0.0115 0.0050 0.0920];
E = [0.6080 0.0020 0.0095 0.0025];

figure
hold on
plot(df,r1,'b')
plot(df,r10,'g')
plot(df,r20,'k')
plot(df,r50,'r')
plot(df,E,'m')
hold off
xlabel('df')
ylabel('power')
legend('r=1','r=10','r=20','r=50','E')

%save KvsE_Max_6_15_5.mat
save KvsE_SPD_6_15_12.mat

%%
%2-D Manifold Study with variate degree of freedom.
%X from Wishart, Y from lognormal.
%log-Euclidean Distance.
clear
tic
sigma = [3 6;6 15];
%sigma = [2.13895422008582	0.299299771505572;0.299299771505572	2.64466935654527];

n = 300;
m = 2*n;

k = 3;
alpha = 0.05;

df = [3 5 10 20];
B = 2000;
A = 1000;

r = 50;%KvsE_SPD_6_15_9.mat
%r = 20;%KvsE_SPD_6_15_8.mat
%r = 10;%KvsE_SPD_6_15_7.mat
%r = 1;%KvsE_SPD_6_15_8.matt

y = cell(1,r);
for mind = 1:length(df)


    X=zeros(2,2,n);
    U=zeros(2,2,n);
    V=zeros(n,3);
    Xv=zeros(n,3);


    for ind = 1:n
        X(:,:,ind) = wishrnd(sigma,df(mind))/df(mind);
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecd2(U(:,:,ind));        
    end
    muhat = mean(V);
    sigmahat = cov(V,1);
    for pind = 1:B

        parfor rind = 1:r
            S{rind} = mvnrnd(muhat,sigmahat,m);

            [reject(rind) sK(rind)] = KNNTEST(V,S{rind},alpha,k);
            
        end
        [rejectE(pind)] = etest_mv(V,S{1},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r),0,1));

    end
    powerE(mind)=mean(rejectE);

    powerMax(mind)=mean(RMax);

end
toc
powerE
powerMax

save KvsE_SPD_6_15_7.mat

E = [0.9830 0.0395 0.0025 0.0025];%NNT_SPD_6_15_6.mat
r1 = [0.9955 0.0850 0.0685 0.0650];
r10 = [1 0.8565 0.0510 0.0015];
r20 = [0.9615 0.6090 0.0355 0.1040];
r50 = [1 0.8070 0.0005 0.0085]

figure
hold on
plot(df,r1,'b')
plot(df,r10,'g')
plot(df,r20,'k')
plot(df,r50,'r')
plot(df,E,'m')
hold off
xlabel('df')
ylabel('power')
legend('r=1','r=10','r=20','r=50','E')
