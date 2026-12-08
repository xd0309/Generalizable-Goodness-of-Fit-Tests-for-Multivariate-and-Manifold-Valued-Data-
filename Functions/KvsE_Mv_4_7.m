

clear
tic

n = [100 200 300];
r = 0.5;%KvsE_Mv_4_7_1.mat
r = 0.2;%KvsE_Mv_4_7_2.mat
m = r*n;
alpha = 0.05;

k = 5;
A = 1000;
B = 1000;

d = [2 3 4 5];


powerE = zeros(length(d),length(n));
powerK = zeros(length(d),length(n));


for cind = 1:length(n)
    for qind = 1:length(d)
        mu = rand(d(qind),1);
        sig = SPD(d(qind));

        x = mvnrnd(mu,sig,n(cind));
        x1 = x(1:(1-r)*n(cind),:);
        x2 = x(((1-r)*n(cind)+1):n(cind),:);
        muhat = mean(x1);
        sighat = cov(x1,1);

        for pind = 1:B


            a = cell(A,1);
            b = cell(A,1);
            parfor i = 1:A
                Boot = mvnrnd(muhat,sighat,n(cind));
                a{i} = mean(Boot);
                b{i} = cov(Boot,1);
            end
            amat= cell2mat(a);
            muA = mean(amat);
            sum_matrix = zeros(d(qind),d(qind));

            % Loop through each cell array and add the matrices together
            for l = 1:numel(b)
                current_cell = b{l};
                sigA = sum_matrix+current_cell;
                sum_matrix = sigA;
            end
            sigA = sigA/A;
            y = mvnrnd(muA,sigA,m(cind));
            [reject(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
            rejectE(pind) = etest_mv(x2,y,A,alpha);

        end
        powerE(qind,cind) = mean(rejectE);
        powerK(qind,cind) = mean(reject);

    end


end
toc

powerE
powerK

save KvsE_Mv_4_7_2.mat


%
%
E = powerE;
P1 = powerK(1,:);
P2 = powerK(2,:);
P3 = powerK(3,:);
P4 = powerK(4,:);

figure
hold on
plot(n,P1,'r')
plot(n,P2,'k')
plot(n,P3,'g')
plot(n,P4,'b')
hold off
xlabel('dimension')
ylabel('power')
legend('d=2','d=3','d=4','d=5')

%%

clear
tic

n = 500;
r = 0.5;

m = r*n;
alpha = 0.05;

k = 5;
A = 1000;
B = 1000;

d = [2 3 4 5];


powerE = zeros(length(d),length(n));
powerK = zeros(length(d),length(n));


for cind = 1:length(n)
    for qind = 1:length(d)
        mu = rand(d(qind),1);
        sig = SPD(d(qind));

        x = mvnrnd(mu,sig,n(cind));
        x1 = x(1:(1-r)*n(cind),:);
        x2 = x(((1-r)*n(cind)+1):n(cind),:);
        muhat = mean(x1);
        sighat = cov(x1,1);

        for pind = 1:B


            a = cell(A,1);
            b = cell(A,1);
            parfor i = 1:A
                Boot = mvnrnd(muhat,sighat,n(cind));
                a{i} = mean(Boot);
                b{i} = cov(Boot,1);
            end
            amat= cell2mat(a);
            muA = mean(amat);
            sum_matrix = zeros(d(qind),d(qind));

            % Loop through each cell array and add the matrices together
            for l = 1:numel(b)
                current_cell = b{l};
                sigA = sum_matrix+current_cell;
                sum_matrix = sigA;
            end
            sigA = sigA/A;
            y = mvnrnd(muA,sigA,m(cind));
            [reject(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
            rejectE(pind) = etest_mv(x2,y,A,alpha);

        end
        powerE(qind,cind) = mean(rejectE);
        powerK(qind,cind) = mean(reject);

    end


end
toc

powerE
powerK