clear all;
tic
n = 2000;
m = 200:300:2000;
power = zeros(1,length(n));
B = 2000;
for qind = 1: length(m)
    reject=zeros(B,1);
alpha = 0.05;
E = 0.005;
X = MixNorm(0.5,1,10,3,1,n);
% X = exprnd(5);
for pind = 1:B
[a1 mu1 sig1 a2 mu2 sig2 Q] = EMMG(X, E, 0.5, 1, 1, 0.5, 15, 2);
Mu1 = mu1(end);
Mu2 = mu2(end);
Sig1 = sig1(end);
Sig2 = sig2(end);

Y = MixNorm(a1,Mu1,Mu2,Sig1,Sig2,m(qind));
[reject(pind)] = NNTEST_bif(X,Y,alpha);
end
power(qind) = sum(reject)/B; 
end
plot(m,power);
toc
