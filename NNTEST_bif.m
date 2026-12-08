

function [reject s kount] = NNTEST(x,y,alpha)
% muhat=mean(x);
% sighat=std(x,1);
n = length(x);
m = length(y);
% y = normrnd(muhat,sighat,1,m);
w = [x y];      %combine original sample and bootstrap sample.
D0 = zeros(n+m,n+m);      %build up distance matrix.beta = 10;
A = zeros(n+m,n+m);
v = zeros(n+m,n+m); 
NN(1,:)=1:(n+m);
for i = 1:(n+m)      %define the distance between all observations.
    for j = (i+1):(n+m)
        D0(i,j) = abs(w(i)-w(j));
        D0(j,i) = D0(i,j);
    end
    %[dsort sortind] = sort(D0(i,:));%problem happens here%
    %[minval minind]=min(D0(i,setdiff(1:(n+m),i)));
    [minval minind]=min(D0(i,[1:(i-1) (i+1:(n+m))]));
    NN(2,i)=[minind>=i]*(minind+1)+[minind<i]*minind;
    %NN(2,i) = sortind(2);
end


%NN(1,:)=1:(n+m);
% for L = 1:(n+m)      %Identify the nearest neighbor for each observations.
%     [dsort sortind] = sort(D0(L,:));%problem happens here%
%     NN(2,L) = sortind(2);
% end
dj=zeros(1,n+m);
cj=zeros(1,n+m);
vL=zeros(1,n+m);
for L=1:(n+m)
    vL(L)=sum(prod((NN(:,L))==NN([2 1],:)))==1;
    dj(L)=sum(NN(2,:)==L);
    cj(L)=(dj(L)-1)^2;
end
V1=sum(vL)/(n+m);
cn=sum(cj)/(n+m);
% for i = 1:(n+m)      %Identift the nearest neighbor for each observations.
% [dsort sortind] = sort(D0(i,:));%problem happens here%
% NN(i) = sortind(2);
% end
% M = sort(D0);
% for i = 1:n+m
% for j = 1:n+m
%     M = sort(D0(i,:));
%     A(i,j)=(D0(i,j) == M(2));
% end
% end
% d = sum(A);
% cn = zeros(1,4);
% for k = 1:n+m
%     cn(1,k) = (1/(n+m))*(d(1,k)-1).^2 ;
% end
% cn1 = sum(cn);
% for i = 1:n+m
%     for j = 1:n+m
%         v(i,j) = A(i,j)*A(j,i);
%     end
% end
% vnk = sum(sum(v))/(n+m);
%
% kount = 0;      %Determine which distribution each NN from. Count the number of times NN is from the same distribution.
% for lnd = 1:(n+m)
%     if lnd <= n
%         if NN(2,lnd) <= n
%             kount = kount+1;
%         end
%     end
%     if lnd > n
%         if NN(2,lnd) > n
%             kount = kount+1;
%         end
%     end
% end

kount=sum(prod(NN(:,:)<=[n;n]))+sum(prod(NN(:,:)>[n;n]));

q = 4*(n-1)*(m-1)/((n+m-2)*(n+m-3));
EL = (n*(n-1)+m*(m-1))/(n+m-1);
varL = n*m/(n+m-1)*(q*(1+V1-2/(n+m-1))+(1-q)*cn);
s = (kount-EL)/sqrt(varL);
if s > norminv(1-alpha,0,1)
    reject = 1;
else
    reject = 0;
end
end


