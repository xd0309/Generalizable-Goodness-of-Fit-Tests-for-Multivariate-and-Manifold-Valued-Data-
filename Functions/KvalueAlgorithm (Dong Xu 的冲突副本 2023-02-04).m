clear
tic
alpha = 0.05;
k = 30;
n = 100;
j = 10;
m = n/j;
% mu = 0;
% sig = 1;
x = trnd(2,n,1);
y = reshape(x,m,j);
for ind = 1:k
for i = 1:size(y,1)
    if i==1
        z = y(2:m,:);
        x1 = y(1,:);
    elseif i == m
        z = y(1:m-1,:);
        x1 = y(m,:);
    else
        z1 = y(1:i-1,:);
        z2 = y(i+1:m,:);
        z = [z1; z2];
        x1 = y(i,:);
    end
     zr = reshape(z,n-j,1);
    muhat = mean(zr);
    sighat = cov(zr);
    zb = normrnd(muhat,sighat,n-m,1);
    [reject(i) s(i)] = KNNTEST(x1',zb,alpha,ind);
    
end
Sk(ind) = sum(reject);
end
Sk
toc