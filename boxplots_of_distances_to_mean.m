% All 42 dimensions
xdist42=diag((x-wbar)*(x-wbar)');
ydist42=diag((y-wbar)*(y-wbar)');
fdist42=[xdist42;ydist42];
g=[zeros(n2,1);ones(m,1)];
figure(42)
boxplot(fdist42,g)

% Just first 2 dimensions

xdist2=diag((x(:,1:2)-wbar(:,1:2))*(x(:,1:2)-wbar(:,1:2))');
ydist2=diag((y(:,1:2)-wbar(:,1:2))*(y(:,1:2)-wbar(:,1:2))');

fdist2=[xdist2;ydist2];
g=[zeros(100,1);ones(150,1)];
figure(2)
boxplot(fdist2,g)


% Just first 12 dimensions

xdist12=diag((x(:,1:12)-wbar(:,1:12))*(x(:,1:12)-wbar(:,1:12))');
ydist12=diag((y(:,1:12)-wbar(:,1:12))*(y(:,1:12)-wbar(:,1:12))');

fdist12=[xdist12;ydist12];
g=[zeros(100,1);ones(150,1)];
figure(12)
boxplot(fdist12,g)

% Just first 22 dimensions

xdist22=diag((x(:,1:22)-wbar(:,1:22))*(x(:,1:22)-wbar(:,1:22))');
ydist22=diag((y(:,1:22)-wbar(:,1:22))*(y(:,1:22)-wbar(:,1:22))');

fdist22=[xdist22;ydist22];
g=[zeros(100,1);ones(150,1)];
figure(22)
boxplot(fdist22,g)