%High dimension Manifold Study with variate dimensions and fix degrees of freedom.
%X from Wishart, Y from lognormal.
%Euclidean Distance.

clear
tic
df = 2;
n = 220;
m = 2*n;
B = 2;
r = 1;
k = 3;
A = 2;
alpha = 0.05;
p = [8 12 16 20];%KvsE_HighD_1.mat
q = p.*(p+1)/2;


mind = 1;
for mind = 1:length(p)
sigma = 10*SPD(p(mind));

    X=zeros(p(mind),p(mind),n);
    U=zeros(p(mind),p(mind),n);
    V=zeros(n,q(mind));
    Xv=zeros(n,q(mind));


    for ind = 1:n
        X(:,:,ind) = wishrnd(sigma,df)/df;
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecdS2(U(:,:,ind));
        Xv(ind,:) = vecdS2(X(:,:,ind));
    end
    muhat = mean(V);
    sigmahat = cov(V,1);
    for pind = 1:B

        for rind = 1:r
            S{rind} = mvnrnd(muhat,sigmahat,m);
            R{rind} = dataexpS(S{rind});
            Rv{rind} = zeros(m,q(mind));
            for ind = 1:m
                Rv{rind}(ind,:) = vecdS2(R{rind}(:,:,ind));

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

save KvsE_HighD_8_17_1.mat

figure
hold on
plot(df,powerE,'b')
plot(df,powerMax,'r')
xlabel('degree of freedom')
ylabel('power') 
legend('Energy','UI')
