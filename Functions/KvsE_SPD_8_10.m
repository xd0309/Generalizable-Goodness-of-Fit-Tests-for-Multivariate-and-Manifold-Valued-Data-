%2-D Manifold Study with variate degree of freedom.
%X from Wishart, Y from lognormal.
%Euclidean Distance.

clear
tic
sigma = [3 6;6 15];
df = [2 5 10 15 20];

%n = 200;%KvsE_SPD_8_10_1.mat
%n = 150;%KvsE_SPD_8_10_2.mat
n = 120;%KvsE_SPD_8_10_3.mat
m = 2*n;
B = 2000;
r = 50;
k = 3;
A = 2000;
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

save KvsE_SPD_8_10_3.mat

figure
hold on
plot(df,powerE,'b')
plot(df,powerMax,'r')
xlabel('degree of freedom')
ylabel('power') 
legend('Energy','UI')
%%
%2-D Manifold Study with variate degree of freedom.
%X from Wishart, Y from lognormal.
%Euclidean Distance.

clear
tic
sigma = [3 6;6 15];
df = [2 5 10 15 20];
n = 100;%KvsE_Max_6_15_1.mat 
m = 2*n;
B = 2000;
r = 50;
y = cell(1,r);
k = 3;
A = 2000;
alpha = 0.05;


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

save  KvsE_SPD_8_10_3.mat


figure
hold on
plot(df,powerE,'b')
plot(df,powerMax,'r')
xlabel('degree of freedom')
ylabel('power') 
legend('KNN','MAX')