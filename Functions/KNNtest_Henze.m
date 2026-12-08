
function [reject] = KNNtest_Henze(x,y,alpha,k)

n = size(x,1);
m = size(y,1);
w = [x y];  %combine original sample and bootstrap sample.
D0 = zeros(n+m,n+m);      %build up distance matrix.beta = 10;
Ak = zeros(n+m,n+m,k);
v = zeros(n+m,n+m);
aplus=zeros(n+m,n+m);
ck=zeros(1,n+m);
dk=zeros(1,n+m);


for i = 1:(n+m)      %define the distance between all observations.
    for j = (i+1):(n+m)
        D0(i,j) = abs(w(i)-w(j));
        D0(j,i) = D0(i,j);
    end
end
% D0=squareform(pdist(w));
for kind = 1:k
    for l = 1:(n+m)      %Identift the nearest neighbor for each observations.
        [dsort sortind] = sort(D0(l,:));
        NN(l,kind) = sortind(kind+1);
        % NN(l) = sortind(2);
    end
end
for i = 1:n+m            %Ak is the a_ij(r) matrix in Henze paper
    for j = 1:n+m
        for kind = 1:k
            %     M = sort(D0(i,:));
            Ak(i,j,kind)=(j == NN(i,kind));
        end
        
    end
end
% for j = 1:n+m            %dk is the d_j^k in Henze paper
%     dk(j) = sum(sum(Ak(j,:,:)))-1;
%     ck(j) = (dk(j)-k)^2;
% end

% for k = 1:n+m
%     cn(1,k) = (1/(n+m))*(d(1,k)-1).^2 ;
% end
% cn1 = sum(cn);
tic
for j = 1:n+m                 %aplus is that a^+(ij) in Henze paper
    for i = 1:n+m
%         dk(j) = sum(sum(Ak(j,:,:)));
%     ck(j) = (dk(j)-k)^2;
        aplus(i,j) = sum(Ak(i,j,:));
%         v(i,j) = aplus(i,j)*aplus(i,j);
    end
    dk(j) = sum(aplus(:,j));
    ck(j) = (dk(j)-k)^2;
 end
cnk = (sum(ck))/((n+m)*k); 
for i = 1:(n+m)      
    for j = 1:(n+m)
        v(i,j) = aplus(i,j)*aplus(j,i);
    end
end

vnk = sum(sum(v))/((n+m)*k);%the v_n^k by using KNN
toc

kount = 0;      %Determine which distribution each NN from. Count the number of times NN is from the same distribution.
for r = 1:k
for lnd = 1:(n+m)  %Need consider about the KNN
    if lnd <= n                         %Problem: how to decide the value of kount?
        if NN(lnd,r) <= n                 % 1st way: Just verify KNN is from the same sample of observation, if it is, kount=0 o.w. kount=1
            kount = kount+1;                      
        end                             %2nd way: Verify NN to KNN, and use binomial theory to decide the value of kount(1 or 0)
    end                                 %3rd way: Verify NN to KNN, each time they come from the same sample of observation, kount = 0, o.w. kount =1. For each observation, count the total value of its kount.
    if lnd > n
        if NN(lnd,r) > n
            kount = kount+1;
        end
    end
    
end
end
q = 4*(n-1)*(m-1)/((n+m-2)*(n+m-3));
EL = k*(n*(n-1)+m*(m-1))/(n+m-1);
varL = (k*n*m)/(n+m-1)*(q*(1+vnk-(2*k)/(n+m-1))+(1-q)*cnk);
s = (kount-EL)/sqrt(varL);
if s > norminv(1-alpha,0,1)
    reject = 1;
else
    reject = 0;
end
end

