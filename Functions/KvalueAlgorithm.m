clear
tic
alpha = 0.05;
k = 10;
n = 20;
j = 10;
m = n/j;
% mu = 0;
% sig = 1;
x = trnd(2,n,1);
y = reshape(x,m,j);
for ind = 1:k
for i = 1:size(y,1)
    if i==1
        z = y(2:10,:);
        x1 = y(1,:);
    elseif i == 10
        z = y(1:9,:);
        x1 = y(10,:);
    else
        z1 = y(1:i-1,:);
        z2 = y(i+1:10,:);
        z = [z1; z2];
        x1 = y(i,:);
    end
     z = reshape(z,n-m,1);
    muhat = mean(z);
    sighat = cov(z);
    zb = normrnd(muhat,sighat,n-m,1);
     [reject(i) s(i)] = KNNTEST(x1',zb,alpha,ind);
    
end
Sk(ind) = sum(reject);
end
Sk
toc