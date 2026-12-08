clear
tic
df = 20;
sigma = SPD(df);
n = 100;%KvsE_Max_6_15_1.mat 
m = 2*n;

r = 50;
y = cell(1,r);
k = 5;

alpha = 0.05;




    X=zeros(df,df,n);
    U=zeros(df,df,n);
    V=zeros(n,df*(df+1)/2);
    Xv=zeros(n,df*(df+1)/2);
    S = cell(1,r);
    R = cell(1,r);
    Rv = cell(1,r);
    reject = zeros(1,r);
    sK = zeros(1,r);

    for ind = 1:n
        X(:,:,ind) = wishrnd(sigma,df)/df;
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecdS2(U(:,:,ind));
        Xv(ind,:) = vecdS2(X(:,:,ind));
    end
    muhat = mean(V);
    sigmahat = cov(V,1);
 

        for rind = 1:r
            S{rind} = mvnrnd(muhat,sigmahat,m);
            R{rind} = dataexpS(S{rind});
            Rv{rind} = zeros(m,df*(df+1)/2);
            for ind = 1:m
                Rv{rind}(ind,:) = vecdS2(R{rind}(:,:,ind));

            end

            [reject(rind), sK(rind)] = KNNTEST(Xv,Rv{rind},alpha,k);
            
        end

        RMax = (max(sK)>=norminv((1-alpha)^(1/r),0,1));

 




toc

%%
clear
tic
df = 20;
sigma = SPD(df);
n = 100;%KvsE_Max_6_15_1.mat 
m = 2*n;
A = 2000;



alpha = 0.05;




    for ind = 1:n
        X(:,:,ind) = wishrnd(sigma,df)/df;
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecdS2(U(:,:,ind));
        Xv(ind,:) = vecdS2(X(:,:,ind));
    end
    muhat = mean(V);
    sigmahat = cov(V,1);


    
            S = mvnrnd(muhat,sigmahat,m);
            R= dataexpS(S);
            Rv = zeros(m,df*(df+1)/2);
            for ind = 1:m
                Rv(ind,:) = vecdS2(R(:,:,ind));

            end
             [rejectE] = etest_new(Xv,Rv,A,alpha);
      
toc

