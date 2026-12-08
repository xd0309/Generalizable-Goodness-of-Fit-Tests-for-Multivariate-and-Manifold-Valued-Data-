clear
tic

alpha = 0.05;
%N = [50 100 200 500 1000];
N = 200;
r = 0.3;
lambda = 1-r;
m = round(r*N);
n = N-m;
B = 1000;
A = 1000;
Reject = zeros(1,B);
k = 1:2:9;
P = [2 5 10 15 20 25 30];%K_12_16.mat
%P = [50 100 150 200 250 300];%K_12_16_high.mat
for pind = 1:length(k)
    for mind = 1:length(P)

        for qind = 1:B
            x = unifrnd(0,1,N,P(mind));
            x1 = x(1:n,:);
            x2 = x((n+1):N,:);


            % Constuct permutation for estimation
            Boot = zeros(n,P(mind));

            Ba = mean(x1);

            Bb = cov(x1,1);
            a = cell(A,1);
            b = cell(A,1);
            parfor i = 1:A

                Boot = mvnrnd(Ba,Bb,n);
                a{i} = mean(Boot);
                b{i} = cov(Boot,1);
            end

            % Get permutation estimate
            amat= cell2mat(a);
            muhat = zeros(P(mind),1);

            for j = 1:P(mind)
                muhat(j) = mean(amat(:,j));
            end
            sum_matrix = zeros(P(mind),P(mind));

            % Loop through each cell array and add the matrices together
            for l = 1:numel(b)
                current_cell = b{l};
                sighat = sum_matrix+current_cell;
                sum_matrix = sighat;
            end

            sighat = sighat/A;

            % Simulate sample
            y =  mvnrnd(muhat,sighat,m);
            % Run test
            Reject(qind) = KNNTEST(x2,y,alpha,k(pind));

        end
        power(pind,mind)=mean(Reject);

    end
end
toc
power

save Kvalue_5_23_1.mat%lambda = 0.4

figure
hold on
plot(k,power(:,1))
plot(k,power(:,2))
plot(k,power(:,3))
plot(k,power(:,4))
plot(k,power(:,5))
plot(k,power(:,6))
%plot(k,power(:,7))
xlabel("k")
ylabel('power')
legend("d=2","d=5","d=10","d=15","d=20","d=25","d=30")
%legend("d=50","d=100","d=150","d=200","d=250","d=300")
hold off

