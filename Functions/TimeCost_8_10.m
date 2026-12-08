clear
tic
sigma = [3 6;6 15];
df = 2;
n = 100;%KvsE_Max_6_15_1.mat 
m = 2*n;

r = 10;
y = cell(1,r);
k = 5;

alpha = 0.05;




    X=zeros(2,2,n);
    U=zeros(2,2,n);
    V=zeros(n,3);
    Xv=zeros(n,3);
    S = cell(1,r);
    R = cell(1,r);
    Rv = cell(1,r);
    reject = zeros(1,r);
    sK = zeros(1,r);

    for ind = 1:n
        X(:,:,ind) = wishrnd(sigma,df)/df;
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecd2(U(:,:,ind));
        Xv(ind,:) = vecd2(X(:,:,ind));
    end
    muhat = mean(V);
    sigmahat = cov(V,1);
 

        for rind = 1:r
            S{rind} = mvnrnd(muhat,sigmahat,m);
            R{rind} = dataexp(S{rind});
            Rv{rind} = zeros(m,3);
            for ind = 1:m
                Rv{rind}(ind,:) = vecd2(R{rind}(:,:,ind));

            end

            [reject(rind), sK(rind)] = KNNTEST(Xv,Rv{rind},alpha,k);
            
        end

        RMax = (max(sK)>=norminv((1-alpha)^(1/r),0,1));

 




toc
% Time spent: 0.716910s
%1.135041s
%%
clear
tic
sigma = [3 6;6 15];
df = 2;
n = 100;%KvsE_Max_6_15_1.mat 
m = 2*n;
A = 2000;



alpha = 0.05;




    for ind = 1:n
        X(:,:,ind) = wishrnd(sigma,df)/df;
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecd2(U(:,:,ind));
        Xv(ind,:) = vecd2(X(:,:,ind));
    end
    muhat = mean(V);
    sigmahat = cov(V,1);


    
            S = mvnrnd(muhat,sigmahat,m);
            R= dataexp(S);
            Rv = zeros(m,3);
            for ind = 1:m
                Rv(ind,:) = vecd2(R(:,:,ind));

            end
             [rejectE] = etest_mv(Xv,Rv,A,alpha);
      
toc

%Time spent: 0.348896s
%0.513943