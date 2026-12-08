%2-D Manifold Study with variate original sample size.
%X from lognormal, Y from wishart.
%Euclidean Distance.
%Figure 6 in the 2nd paper
clear
tic
mu = .01*[300 200 -51];
sigma = .01*[120 -6 3;-6 17 18;3 18 123];




%n = 50:10:100;
n = 10:10:50;
m = 2*n;
%B = 1000;%NNT_SPD_5_23_1.mat
B = 2000;%NNT_SPD_5_23_2.mat
r = 50;
y = cell(1,r);
k = 3;
p = 2;
q = p.*(p+1)/2;
A = 1000;

alpha = 0.05;


% r1 = zeros(1,length(df));
for mind = 1:length(n)

X =  mvnrnd(mu,sigma,n(mind));
        Xv = dataexp(X); %Conctruct a loop to get Likelyhood estimator.
        Xvl = zeros(n(mind),3);
        for i = 1:n(mind)
            Xvl(i,:) = vecd2(Xv(:,:,i));
        end
        Mean = mean(Xv,3);% in paper, Mean  = M
        dfpos=2:100;
        loglik=-1e200*ones(length(dfpos),1);
        Likelyhood=zeros(1,n(mind));
        for df=dfpos
            
            Scale = Mean/df;
            V11 = Scale(1,1);
            V12 = Scale(1,2);
            V21 = Scale(2,1);
            V22 = Scale(2,2);
            V = [V11 V12;V21 V22];
            for ind  = 1:n(mind)
                Likelyhood(ind) = LL_le(V,Xv(:,:,ind),df,p);
            end
            loglik(df)=sum(Likelyhood);
        end
        
        [ml mlind]=max(real(loglik));
        Vopt=Mean/dfpos(mlind);
    for pind = 1:B
        for rind = 1:r
            for ind = 1:m

                Y{rind}(:,:,ind) = wishrnd(Vopt,dfpos(mlind));
                Wv{rind}(ind,:) = vecdS2(Y{rind}(:,:,ind));

            end

            [reject(rind) sK(rind)] = KNNTEST(Xvl,Wv{rind},alpha,k);

        end
        [rejectE(pind)] = etest_mv(Xvl,Wv{1},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r),0,1));
    end
    powerE(mind)=mean(rejectE);
    powerMax(mind)=mean(RMax);

end
toc
powerE
powerMax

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
    plot(n,powerE,'b')
    plot(n,powerMax,'r')
    xlabel('sample size')
    ylabel('power')
    legend('Energy','MAX')

    save KvsE_SPD_6_27_1.mat
%%
%2-D Manifold Study with variate original sample size.
%X from lognormal, Y from wishart.
%Log-Euclidean Distance.
%Figure 6 in the 2nd paper
clear
tic
mu = .01*[300 200 -51];
sigma = .01*[120 -6 3;-6 17 18;3 18 123];


n = 10:10:50;
m = 2*n;
%B = 1000;%NNT_SPD_5_23_1.mat
B = 2000;%NNT_SPD_5_23_2.mat
r = 50;
y = cell(1,r);
k = 3;
p = 2;
q = p.*(p+1)/2;
A = 1000;

alpha = 0.05;


% r1 = zeros(1,length(df));
for mind = 1:length(n)

X =  mvnrnd(mu,sigma,n(mind));
        Xv = dataexp(X); %Conctruct a loop to get Likelyhood estimator.
        Mean = mean(Xv,3);% in paper, Mean  = M
        dfpos=2:100;
        loglik=-1e200*ones(length(dfpos),1);
        Likelyhood=zeros(1,n(mind));
        for df=dfpos
            
            Scale = Mean/df;
            V11 = Scale(1,1);
            V12 = Scale(1,2);
            V21 = Scale(2,1);
            V22 = Scale(2,2);
            V = [V11 V12;V21 V22];
            for ind  = 1:n(mind)
                Likelyhood(ind) = LL_le(V,Xv(:,:,ind),df,p);
            end
            loglik(df)=sum(Likelyhood);
        end
        
        [ml mlind]=max(real(loglik));
        Vopt=Mean/dfpos(mlind);
    for pind = 1:B
        for rind = 1:r
            for ind = 1:m

                Y{rind}(:,:,ind) = wishrnd(Vopt,dfpos(mlind));
                Wv{rind}(ind,:) = vecdS2(logm(Y{rind}(:,:,ind)));

            end

            [reject(rind) sK(rind)] = KNNTEST(X,Wv{rind},alpha,k);

        end
        [rejectE(pind)] = etest_mv(X,Wv{1},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r),0,1));
    end
    powerE(mind)=mean(rejectE);
    powerMax(mind)=mean(RMax);

end
toc
powerE
powerMax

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
    plot(n,powerE,'b')
    plot(n,powerMax,'r')
    xlabel('sample size')
    ylabel('power')
    legend('Energy','MAX')

    save KvsE_SPD_6_27_2.mat