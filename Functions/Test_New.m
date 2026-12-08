%Ktest_11_7_1 K=20,n=200,Best K here should be 17.
%Ktest_11_7_2.mat K=20, n=100, Best K here should be 16.
clear all
tic
load alpha.mat;

%Define some indexs.
n = 100;
d = 1;
K = 20;
r = 50;
reject = zeros(K,r);
y1 = zeros(n,d,r);
y2 = zeros(n,d,r);

%Plug in original sample.
x = trnd(2,n,d);

%Estimate parameters.
mu = mean(x);
sig = cov(x);


for kind = 1:K    
    for rind = 1:r
        y1(:,:,rind) = mvnrnd(mu,sig,n,d);
        y2(:,:,rind) = mvnrnd(mu,sig,n,d);
        [reject(kind,rind) s] = KNNTEST(y1(:,:,rind),y2(:,:,rind),alpha(1),kind);        
    end
    R(kind) = sum(reject(kind,:))/r;
end
toc
 %save Ktest_11_7_3.mat

% figure
% hist(x)
% figure
% hist(y(:,:,1))