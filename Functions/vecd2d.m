function [v] = vecd2[u]
u11 = u(1,1);
u12 = u(1,2);
u22 = sqrt(2)*u(2,2);
v = [u11;u22;u12];
end