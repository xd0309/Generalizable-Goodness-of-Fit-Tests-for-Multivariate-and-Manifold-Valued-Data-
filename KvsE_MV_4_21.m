% MV X MV Uniform, Y MVN

clear
k = 5;
A = 10000;
B = 10000;
n = [100 150 200 250 300];
r = 0.5;
m = r*n;
alpha = 0.05;
d = 2;





powerE = zeros(length(d),length(n));
powerK = zeros(length(d),length(n));
% cind = 2;
% qind = 1;
% pind = 2;
% i = 10;

tic
for cind = 1:length(d)
    for qind = 1:length(n)
        x = unifrnd(-1,1,n(qind),d(cind));
        x1 = x(1:(1-r)*n(qind),:);
        x2 = x(((1-r)*n(qind)+1):n(qind),:);
        mu = mean(x2);
        sig = cov(x2,1);
        a = cell(A,1);
        b = cell(A,1);
        parfor i = 1:A
            Boot = mvnrnd(mu,sig,(1-r)*n(qind));
            a{i} = mean(Boot);
            b{i} = cov(Boot,1);
        end
        % Get permutation estimate
        amat= cell2mat(a);
        for j = 1:d(cind)
            muhat(j) = mean(amat(:,j));
        end
        sum_matrix = zeros(d(cind),d(cind));

        % Loop through each cell array and add the matrices together
        for l = 1:numel(b)
            current_cell = b{l};
            sighat = sum_matrix+current_cell;
            sum_matrix = sighat;
        end
        sighat = sighat/A;

        parfor pind = 1:B
            y = mvnrnd(muhat,sighat,(1-r)*n(qind));
            [rejectK(pind), sK(pind)] = KNNTEST(x1,y,alpha,k);
            rejectE(pind) = etest_new(x1,y,A,alpha);

        end

        powerE(cind,qind) = mean(rejectE);
        powerK(cind,qind) = mean(rejectK);

    end
end



toc

powerE
powerK

save('4_21_4.mat');

figure
hold on
plot(n,powerE,'b')
plot(n,powerK,'r')
hold off
xlabel('dimension')
ylabel('power')
title("n=100")
legend('Energy','KNN')

%% MV X MV Uniform, Y MVN

clear
k = 5;
A = 10000;
B = 10000;

n = 100;
r = 0.5;
m = r*n;
alpha = 0.05;
d = [2 3 4 5];





powerE = zeros(length(d),length(n));
powerK = zeros(length(d),length(n));
% cind = 2;
% qind = 1;
% pind = 2;
% i = 10;

tic
for cind = 1:length(d)
    for qind = 1:length(n)
        x = unifrnd(-1,1,n(qind),d(cind));
        x1 = x(1:(1-r)*n(qind),:);
        x2 = x(((1-r)*n(qind)+1):n(qind),:);
        mu = mean(x2);
        sig = cov(x2,1);
        a = cell(A,1);
        b = cell(A,1);
        parfor i = 1:A
            Boot = mvnrnd(mu,sig,(1-r)*n(qind));
            a{i} = mean(Boot);
            b{i} = cov(Boot,1);
        end
        % Get permutation estimate
        amat= cell2mat(a);
        for j = 1:d(cind)
            muhat(j) = mean(amat(:,j));
        end
        sum_matrix = zeros(d(cind),d(cind));

        % Loop through each cell array and add the matrices together
        for l = 1:numel(b)
            current_cell = b{l};
            sighat = sum_matrix+current_cell;
            sum_matrix = sighat;
        end
        sighat = sighat/A;

        parfor pind = 1:B
            y = mvnrnd(muhat,sighat,(1-r)*n(qind));
            [rejectK(pind), sK(pind)] = KNNTEST(x1,y,alpha,k);
            rejectE(pind) = etest_new(x1,y,A,alpha);

        end

        powerE(cind,qind) = mean(rejectE);
        powerK(cind,qind) = mean(rejectK);

    end
end



toc

powerE
powerK

save('4_21_5.mat');
%% MV X MV Uniform, Y MVN

clear
k = 5;
A = 1000;
B = 1000;

%n = 50;%KvsE_MV_4_21_1.mat
n = 100;%KvsE_MV_4_21_2.mat
%n = 150;%KvsE_MV_4_21_3.mat
r = 0.5;
m = r*n;
alpha = 0.05;
d = [100 200 300 400 500];


%d = [10 11 12 13 14 15];


powerE = zeros(length(d),length(n));
powerK = zeros(length(d),length(n));
% cind = 2;
% qind = 1;
% pind = 2;
% i = 10;

tic
for cind = 1:length(d)
    for qind = 1:length(n)
        x = unifrnd(-1,1,n(qind),d(cind));
        x1 = x(1:(1-r)*n(qind),:);
        x2 = x(((1-r)*n(qind)+1):n(qind),:);
        mu = mean(x2);
        sig = cov(x2,1);
        a = cell(A,1);
        b = cell(A,1);
        parfor i = 1:A
            Boot = mvnrnd(mu,sig,(1-r)*n(qind));
            a{i} = mean(Boot);
            b{i} = cov(Boot,1);
        end
        % Get permutation estimate
        amat= cell2mat(a);
        for j = 1:d(cind)
            muhat(j) = mean(amat(:,j));
        end
        sum_matrix = zeros(d(cind),d(cind));

        % Loop through each cell array and add the matrices together
        for l = 1:numel(b)
            current_cell = b{l};
            sighat = sum_matrix+current_cell;
            sum_matrix = sighat;
        end
        sighat = sighat/A;

        parfor pind = 1:B
            y = mvnrnd(muhat,sighat,(1-r)*n(qind));
            [rejectK(pind), sK(pind)] = KNNTEST(x1,y,alpha,k);
            rejectE(pind) = etest_new(x1,y,A,alpha);

        end

        powerE(cind,qind) = mean(rejectE);
        powerK(cind,qind) = mean(rejectK);

    end
end



toc

powerE
powerK

save KvsE_MV_4_21_3.mat
save('4_21_2.mat');

figure
hold on
plot(d,powerE,'b') 
plot(d,powerK,'r')
hold off
xlabel('dimension')
ylabel('power')
title("n=100")
legend('Energy','KNN')

