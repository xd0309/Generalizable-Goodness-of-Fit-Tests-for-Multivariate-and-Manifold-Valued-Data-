%2-D Manifold Study with variate degree of freedom.
%X from Wishart, Y from lognormal.
%Euclidean Distance.
clear
tic
sigma = [3 6;6 15];
df = 5:10:65;
%n = 100;%KvsE_Max_6_15_1.mat
n = 200;%KvsE_Max_6_15_2.mat 
m = 2*n;
B = 2000;% NNT_SPD_5_21_4.mat
r = 50;
y = cell(1,r);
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
    powerR(mind)=mean(rejectE);
    powerMax(mind)=mean(RMax);

end
toc
powerR
powerMax

save KvsE_Max_6_15_3.mat

% figure
% hold on
% plot(m,mpgx1,'b')
% plot(m,mpgx2,'k')
% plot(m,mpgx3,'g')
% plot(m,mpgx4,'y')
% plot(m,mpgx5,'r')
% figure
% hold on
% plot(m,Mpgx1,'b')
% plot(m,Mpgx2,'k')
% plot(m,Mpgx3,'g')
% plot(m,Mpgx4,'y')
% plot(m,Mpgx5,'r')
figure
hold on
plot(df,powerR,'b')
plot(df,powerMax,'r')
xlabel('degree of freedom')
ylabel('power') 
legend('KNN','MAX')
%save NNT_SPD_5_21_4.mat

%%
%2-D Manifold Study with variate dimensions.
%X from lognormal, Y from Wishart.
%Euclidean Distance.
clear
tic

n = 20;%NNT_SPD_5_21_2.mat
n = 100;%NNT_SPD_5_21_3.mat
m = 2*n;
B = 1000;
r = 50;
y = cell(1,r);
k = 1;
p = 2;
q = p.*(p+1)/2;
mu = rand(1,q);
sigma = SPD(q);

alpha = 0.05;
powerMax = zeros(1,length(p));
powerR = zeros(1,length(p));


for mind = 1:100
    mu = rand(1,q);
    sigma = SPD(q);

    X =  mvnrnd(mu(1:q),sigma(1:q,1:q),n);
    Xv = dataexpS(X);
    Xvl = zeros(n,q);
    for i = 1:n
        %cv(i,:) = vecdS2(Xv(:,:,i));
        Xvl(i,:) = vecdS2(Xv(:,:,i));
    end
    Mean = mean(Xv,3);% in paper, Mean  = M
    dfpos=(p):100;
    loglik=-1e200*ones(length(dfpos),1);
    Likelyhood=zeros(1,n);
    for df=dfpos
        V = Mean/df;
        %Scale = Mean/df;
        %V11 = Scale(1,1);
        %V12 = Scale(1,2);
        %V21 = Scale(2,1);
        %V22 = Scale(2,2);
        %V = [V11 V12;V21 V22];
        for ind  = 1:n
            Likelyhood(ind) = LL_le(V,Xv(:,:,ind),df,p);
        end
        loglik(df)=sum(Likelyhood);
    end
    [ml,mlind]=max(real(loglik));
    Vopt=Mean/dfpos(mlind);
    for pind = 1:B
        for rind = 1:r
            for ind = 1:m

                Y{rind}(:,:,ind) = wishrnd(Vopt,dfpos(mlind));
                Wv{rind}(ind,:) = vecdS2(Y{rind}(:,:,ind));

            end

            [reject(rind) sK(rind)] = KNNTEST(Xvl,Wv{rind},alpha,k);

        end
        Reject(pind) = KNNTEST(Xvl,Wv{1},alpha,k);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r),0,1));
    end
    powerR(mind)=mean(Reject);
    powerMax(mind)=mean(RMax);
end



toc
mean(powerR)
mean(powerMax)

save NNT_SPD_5_21_3.mat


figure
hold on
plot(powerR,'b')
plot(powerMax,'r')
xlabel('degree of freedom')
ylabel('power')
legend('KNN','MAX')

%%
%Euclidean Distance.
clear
tic
sigma = [3 6;6 15];
df = [2 5 10 20 50];
n = 200;
m = 2*n;
%B = 1000;% NNT_SPD_5_21_1.mat
B = 2000;% NNT_SPD_5_21_4.mat
r = 50;
y = cell(1,r);
k = 1;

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
        Reject(pind) = KNNTEST(Xv,Rv{1},alpha,k);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r),0,1));

    end
    powerR(mind)=mean(Reject);
    powerMax(mind)=mean(RMax);

end
toc
powerR
powerMax
 
save NNT_SPD_5_21_5_redo.mat

figure
hold on
plot(df,powerR,'b')
plot(df,powerMax,'r')
xlabel('degree of freedom')
ylabel('power') 
legend('KNN','MAX')