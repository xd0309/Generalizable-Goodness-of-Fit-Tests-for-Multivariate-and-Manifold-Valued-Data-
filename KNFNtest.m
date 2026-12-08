

function [reject sK] = KNFNTEST(x,y,alpha,k)
% muhat=mean(x);
% sighat=std(x,1);
% y = normrnd(muhat,sighat,1,m);
n = size(x,1);
m = size(y,1);
w = [x;y];      %combine original sample and bootstrap sample.
D0 = zeros(n+m,n+m);      %build up distance matrix.beta = 10;
Ak = zeros(n+m,n+m);
v = zeros(n+m,n+m);
% NN(1,:)=1:(n+m);
aplus=zeros(n+m,n+m);
ck=zeros(1,n+m);
dk=zeros(1,n+m);
NN1=zeros(n+m,k);
NN2=zeros(n+m,k);

D0=squareform(pdist(w)); %define the distance between all observations.
INFT = inf*ones(n+m,1);
D1 = D0+diag(INFT);

for l = 1:(n+m)      %Identify the nearest neighbor for each observations.
    [dsort sortind] = mink(D1(l,:),k);
    NN1(l,:) = sortind(1:(k));
    % NN(l) = sortind(2);
end 

for l = 1:(n+m)      %Identify the nearest neighbor for each observations.
    [dsort sortind] = maxk(D0(l,:),k);
    NN2(l,:) = sortind(1:(k));
    % NN(l) = sortind(2);
end 

%NN(1,:)=1:(n+m);
% for L = 1:(n+m)      %Identify the nearest neighbor for each observations.
%     [dsort sortind] = sort(D0(L,:));%problem happens here%
%     NN(2,L) = sortind(2);
% end
for ind=1:(n+m)
    for kind=1:k
        Ak(ind,NN1(ind,kind),kind)=1;
    end
end
T11=0;
T12=0;
bjk=zeros(n+m,k);
T21=0;
for snd=1:k
    bjk(:,snd)=sum(Ak(:,:,snd),1);
end


T11=0;
T12=0;
T21=0;
T22=0;
for snd=1:k
    for rnd=setdiff(1:k,snd)
        T12=T12+ones(1,n+m)*(Ak(:,:,snd).*Ak(:,:,rnd)')*ones(n+m,1);
        T22=T22+(bjk(:,snd).*bjk(:,rnd))'*ones(n+m,1);
    end
end





Akt=(permute(Ak,[2 1 3]));

T11=ones(1,n+m)*sum(Ak.*Akt,3)*ones(n+m,1);
T21=ones(1,k)*bjk.^2'*ones(n+m,1);
T23=ones(1,n+m)*bjk*ones(k,1);

q = 4*(n-1)*(m-1)/((n+m-2)*(n+m-3));

EL = 2*k*(n+m);

varLg2 = 2*((n*m)/(n+m-1))*(q*(k-(2*k^2)/(n+m-1)+T11/(n+m)+T12/(n+m))+(1-q)*(T21/(n+m)+(1*T22)/(n+m)-(2*k*T23)/(n+m)+k^2));

%Determine which distribution each NN from. Count the number of times NN is from the same distribution.
kountN=ones(1,n)*(NN1(1:n,:)<=n)*ones(k,1)+ones(1,m)*(NN1((n+1):(n+m),:)>n)*ones(k,1);
kountF=ones(1,n)*(NN2(1:n,:)>n)*ones(k,1)+ones(1,m)*(NN2((n+1):(n+m),:)<=n)*ones(k,1);

sK = (kountN+kountF-EL)/sqrt(varLg2);

reject= sK > norminv(1-alpha,0,1);
end


