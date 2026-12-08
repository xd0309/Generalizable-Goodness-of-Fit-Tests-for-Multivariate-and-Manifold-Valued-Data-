%2-D Manifold Study with variate degrees of freedom of wishart variable.
%X from lognormal, Y from wishart.
%Euclidean Distance.
%Figure 5 in the 2nd paper
clear
tic

n = 100;
m = 2*n;
%B = 1000;%NNT_SPD_5_23_1.mat
B = 2000;%NNT_SPD_5_23_2.mat
r = 5;
y = cell(1,r);
k = 3;
p = 2:2:8;%
q = p.*(p+1)/2;
A = 1000;
mu = 0.01.*rand(1,max(q));
sigma = .01*SPD(max(q));

alpha = 0.05;

mind = 1;

% r1 = zeros(1,length(df));
for mind = 1:length(p)

    X =  mvnrnd(mu(1:q(mind)),sigma(1:q(mind),1:q(mind)),n);
    Xv = dataexpS(X); %Conctruct a loop to get Likelyhood estimator.
    Xvl = zeros(n,q(mind));
    for i = 1:n
        Xvl(i,:) = vecdS2(Xv(:,:,i));
    end
    Mean = mean(Xv,3);% in paper, Mean  = M
    dfpos=(p(mind)):100;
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
            Likelyhood(ind) = LL_le(V,Xv(:,:,ind),df,p(mind));
        end
        loglik(df)=sum(Likelyhood);
    end

    [ml mlind]=max(real(loglik));
    Vopt=Mean/dfpos(mlind);
    for pind = 1:B
        for rind = 1:r
            Y{rind} = zeros(p(mind),p(mind),m);
            Wv{rind} = zeros(m,q(mind));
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

    figure
    hold on
    plot(p,powerE,'b')
    plot(p,powerMax,'r')
    xlabel('dimension')
    ylabel('power')
    legend('Energy','MAX')

save KvsE_SPD_6_29_1.mat

%%
%2-D Manifold Study with variate degrees of freedom of wishart variable.
%X from lognormal, Y from wishart.
%Log-Euclidean Distance.
%Figure 5 in the 2nd paper
clear
tic

n = 100;
m = 2*n;

B = 2000;
r = 5;
y = cell(1,r);
k = 3;
p = 2:2:8;
q = p.*(p+1)/2;
A = 1000;
mu = 0.01.*rand(1,max(q));
sigma = .01*SPD(max(q));

alpha = 0.05;

mind = 1;

% r1 = zeros(1,length(df));
for mind = 1:length(p)

    X =  mvnrnd(mu(1:q(mind)),sigma(1:q(mind),1:q(mind)),n);
    Xv = dataexpS(X); %Conctruct a loop to get Likelyhood estimator.
    Mean = mean(Xv,3);% in paper, Mean  = M
    dfpos=(p(mind)):100;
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
            Likelyhood(ind) = LL_le(V,Xv(:,:,ind),df,p(mind));
        end
        loglik(df)=sum(Likelyhood);
    end

    [ml mlind]=max(real(loglik));
    Vopt=Mean/dfpos(mlind);
    for pind = 1:B
        for rind = 1:r
            Y{rind} = zeros(p(mind),p(mind),m);
            Wv{rind} = zeros(m,q(mind));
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

    figure
    hold on
    plot(p,powerE,'b')
    plot(p,powerMax,'r')
    xlabel('dimension')
    ylabel('power')
    legend('Energy','UI')

save KvsE_SPD_6_29_2.mat