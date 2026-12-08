
function [z] = dataexpS(x)
%%This function is used to transfer each row of a certain matrix to a
%%matrix, like [a b c] to [a 1/sqrt(2)*c;1/sqrt(2)*c b]; then get the
%%matrix exponetial of the result.
p = size(x,1);
s = size(x,2);
n = sqrt(2.*s+0.25)-0.5;
z = zeros(n,n,p);
for i = 1:p
    pl = 1;
    const = 0.5;
    for j = 1:n
        pu = pl+n-j;
        z(:,:,i) = z(:,:,i)+diag(x(i,pl:pu),j-1)*const;
        pl = pl+n-j+1;
        const = 1/sqrt(2);
    end
    z(:,:,i) = z(:,:,i) +z(:,:,i)';
    z(:,:,i) = expm(z(:,:,i));
end
end

